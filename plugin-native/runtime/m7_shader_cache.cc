#include "m7_hooks.h"

#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <objc/message.h>
#include <objc/runtime.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "mlx/backend/common/metal_kernel.h"

extern "C" void* objc_autoreleasePoolPush(void);
extern "C" void objc_autoreleasePoolPop(void* pool);

namespace MTL {
class ComputePipelineState;
}

namespace mlx::core::metal {
class Device;
}

namespace metaljax {
namespace {

constexpr unsigned long kMtlPipelineOptionFailOnBinaryArchiveMiss = 1UL << 2;
constexpr uint32_t kBlobMagic = 0x43534A4Du;  // "MJSC" little-endian
constexpr size_t kBlobHeaderBytes = 16;       // magic(4) + ver(4) + len(4) + crc(4)
constexpr uint32_t kBlobVersion = 1;

// Measured on macOS 27.0.1 / Apple M5 Max (4-block grad, warm subprocess):
//   - Stock MLX (macOS MTLCompilerService OS cache): 0.1209s (cold: 1.9048s)
//   - Custom MTLBinaryArchive disk cache HIT:        0.6631s (miss: 1.3243s)
// Therefore disk archiving is OPT-IN (METALJAX_SHADER_CACHE=1) rather than
// default-ON, avoiding a 5.5x cold-start regression on macOS 27+.
bool EnvEnabled(const char* name) {
  const char* raw = std::getenv(name);
  if (!raw || raw[0] == '\0') return false;
  std::string v(raw);
  for (char& c : v) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return v == "1" || v == "true" || v == "on" || v == "yes";
}

bool ShaderCacheDebugLog() {
  const char* dbg = std::getenv("METALJAX_DEBUG");
  if (dbg && std::strcmp(dbg, "1") == 0) return true;
  const char* log = std::getenv("METALJAX_SHADER_CACHE_LOG");
  return log && std::strcmp(log, "1") == 0;
}

std::string SanitizePathComponent(const std::string& s) {
  std::string out;
  out.reserve(s.size());
  for (char c : s) {
    if (std::isalnum(static_cast<unsigned char>(c)) || c == '.' || c == '_' ||
        c == '-') {
      out.push_back(c);
    } else if (!out.empty() && out.back() != '_') {
      out.push_back('_');
    }
  }
  while (!out.empty() && out.back() == '_') out.pop_back();
  return out.empty() ? "unknown" : out;
}

std::string Sha256Hex(const std::string& data) {
  unsigned char digest[CC_SHA256_DIGEST_LENGTH];
  CC_SHA256(data.data(), static_cast<CC_LONG>(data.size()), digest);
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out(CC_SHA256_DIGEST_LENGTH * 2, '0');
  for (size_t i = 0; i < CC_SHA256_DIGEST_LENGTH; ++i) {
    out[i * 2] = kHex[(digest[i] >> 4) & 0xF];
    out[i * 2 + 1] = kHex[digest[i] & 0xF];
  }
  return out;
}

uint32_t Crc32(const uint8_t* data, size_t len) {
  uint32_t crc = 0xFFFFFFFFu;
  for (size_t i = 0; i < len; ++i) {
    crc ^= data[i];
    for (int b = 0; b < 8; ++b) {
      const uint32_t mask = -(crc & 1u);
      crc = (crc >> 1) ^ (0xEDB88320u & mask);
    }
  }
  return ~crc;
}

bool MkdirP(const std::string& dir) {
  if (dir.empty()) return false;
  std::string cur;
  cur.reserve(dir.size());
  size_t i = 0;
  if (dir[0] == '/') {
    cur.push_back('/');
    i = 1;
  }
  while (i <= dir.size()) {
    const size_t slash = dir.find('/', i);
    const std::string part =
        slash == std::string::npos ? dir.substr(i) : dir.substr(i, slash - i);
    if (!part.empty()) {
      if (!cur.empty() && cur.back() != '/') cur.push_back('/');
      cur += part;
      if (::mkdir(cur.c_str(), 0755) != 0 && errno != EEXIST) {
        return false;
      }
    }
    if (slash == std::string::npos) break;
    i = slash + 1;
  }
  struct stat st;
  return ::stat(dir.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

bool FileExistsNonEmpty(const std::string& path) {
  struct stat st;
  return ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode) &&
         st.st_size > 0;
}

std::string MakeTempPath(const std::string& final_path) {
  const auto pid = static_cast<unsigned long long>(::getpid());
  const auto tid = static_cast<unsigned long long>(
      std::hash<std::thread::id>{}(std::this_thread::get_id()));
  static std::atomic<unsigned long long> seq{0};
  const unsigned long long n = seq.fetch_add(1, std::memory_order_relaxed);
  return final_path + ".tmp." + std::to_string(pid) + "." +
         std::to_string(tid) + "." + std::to_string(n);
}

std::string ReadOsBuild() {
  char buf[128] = {0};
  size_t len = sizeof(buf) - 1;
  if (::sysctlbyname("kern.osversion", buf, &len, nullptr, 0) == 0 &&
      buf[0] != '\0') {
    return SanitizePathComponent(std::string(buf));
  }
  return "unknown_os";
}

// ObjC helpers (pure C++17, zero ARC, zero extra framework link flags).
inline void ObjcRelease(void* obj) {
  if (!obj) return;
  static SEL sel = sel_registerName("release");
  reinterpret_cast<void (*)(void*, SEL)>(objc_msgSend)(obj, sel);
}

inline void* ObjcAllocInit(const char* cls_name) {
  Class cls = objc_getClass(cls_name);
  if (!cls) return nullptr;
  static SEL sel_alloc = sel_registerName("alloc");
  static SEL sel_init = sel_registerName("init");
  void* raw = reinterpret_cast<void* (*)(Class, SEL)>(objc_msgSend)(
      cls, sel_alloc);
  if (!raw) return nullptr;
  return reinterpret_cast<void* (*)(void*, SEL)>(objc_msgSend)(raw, sel_init);
}

inline void* NSStringFromUtf8(const std::string& s) {
  Class cls = objc_getClass("NSString");
  if (!cls) return nullptr;
  static SEL sel = sel_registerName("stringWithUTF8String:");
  return reinterpret_cast<void* (*)(Class, SEL, const char*)>(objc_msgSend)(
      cls, sel, s.c_str());
}

inline void* NSURLFromFilePath(const std::string& path) {
  Class cls = objc_getClass("NSURL");
  if (!cls) return nullptr;
  void* ns_path = NSStringFromUtf8(path);
  if (!ns_path) return nullptr;
  static SEL sel = sel_registerName("fileURLWithPath:");
  return reinterpret_cast<void* (*)(Class, SEL, void*)>(objc_msgSend)(
      cls, sel, ns_path);
}

inline void* NSArrayWithOne(void* obj) {
  Class cls = objc_getClass("NSArray");
  if (!cls || !obj) return nullptr;
  static SEL sel = sel_registerName("arrayWithObject:");
  return reinterpret_cast<void* (*)(Class, SEL, void*)>(objc_msgSend)(
      cls, sel, obj);
}

inline std::string NSErrorMessage(void* err) {
  if (!err) return "";
  static SEL sel_desc = sel_registerName("localizedDescription");
  static SEL sel_utf8 = sel_registerName("UTF8String");
  void* desc = reinterpret_cast<void* (*)(void*, SEL)>(objc_msgSend)(
      err, sel_desc);
  if (!desc) return "";
  const char* c = reinterpret_cast<const char* (*)(void*, SEL)>(objc_msgSend)(
      desc, sel_utf8);
  return c ? std::string(c) : "";
}

inline std::string MtlDeviceName(void* mtl_dev) {
  if (!mtl_dev) return "unknown_gpu";
  static SEL sel_name = sel_registerName("name");
  static SEL sel_utf8 = sel_registerName("UTF8String");
  void* ns = reinterpret_cast<void* (*)(void*, SEL)>(objc_msgSend)(
      mtl_dev, sel_name);
  if (!ns) return "unknown_gpu";
  const char* c = reinterpret_cast<const char* (*)(void*, SEL)>(objc_msgSend)(
      ns, sel_utf8);
  return c ? SanitizePathComponent(std::string(c)) : "unknown_gpu";
}

void* GetSystemMtlDevice() {
  static std::once_flag once;
  static void* g_dev = nullptr;
  std::call_once(once, [] {
    using CreateDevFn = void* (*)();
    auto fn = reinterpret_cast<CreateDevFn>(
        ::dlsym(RTLD_DEFAULT, "MTLCreateSystemDefaultDevice"));
    if (!fn) {
      // Ensure Metal.framework is loaded even before MLX lazily pulls it.
      void* handle = ::dlopen(
          "/System/Library/Frameworks/Metal.framework/Metal", RTLD_LAZY);
      if (handle) {
        fn = reinterpret_cast<CreateDevFn>(
            ::dlsym(handle, "MTLCreateSystemDefaultDevice"));
      }
    }
    if (fn) {
      g_dev = fn();  // +1 retained for process lifetime.
    }
  });
  return g_dev;
}

std::string ResolveCacheDir(void* mtl_dev) {
  const char* env_dir = std::getenv("METALJAX_SHADER_CACHE_DIR");
  std::string base;
  if (env_dir && env_dir[0] != '\0') {
    base = env_dir;
  } else {
    const char* home = std::getenv("HOME");
    if (!home || home[0] == '\0') return "";
    base = std::string(home) + "/.cache/metaljax/shaders";
  }
  const std::string dev_tag =
      (mtl_dev ? MtlDeviceName(mtl_dev) : "generic_gpu") + "_" + ReadOsBuild();
  while (!base.empty() && base.back() == '/') base.pop_back();
  return base + "/" + dev_tag;
}

std::string ResolveCacheDirNoMetal() {
  const char* env_dir = std::getenv("METALJAX_SHADER_CACHE_DIR");
  std::string base;
  if (env_dir && env_dir[0] != '\0') {
    base = env_dir;
  } else {
    const char* home = std::getenv("HOME");
    if (!home || home[0] == '\0') return "";
    base = std::string(home) + "/.cache/metaljax/shaders";
  }
  while (!base.empty() && base.back() == '/') base.pop_back();
  return base + "/blobs_" + ReadOsBuild();
}

std::string BuildCompileOptsStr(mlx::core::MathMode math_mode,
                                const std::string& dev_name,
                                const std::string& os_build) {
  return "math_mode=" + std::to_string(static_cast<int>(math_mode)) +
         ";device=" + dev_name + ";os=" + os_build;
}

struct ShaderCacheState {
  std::mutex mu;
  std::unordered_map<std::string, void*> libs;   // lib_hash -> retained MTLLibrary
  std::unordered_map<std::string, void*> psos;   // key_hash -> retained MTLComputePipelineState
  std::unordered_map<std::string, void*> funcs;  // key_hash -> retained MTLFunction
  std::atomic<uint64_t> hits{0};
  std::atomic<uint64_t> misses{0};
  std::atomic<uint64_t> corrupt_drops{0};
  std::atomic<uint64_t> fallbacks{0};
};

ShaderCacheState& GlobalState() {
  static ShaderCacheState* s = new ShaderCacheState();
  return *s;
}

void* CompileMtlLibraryLocked(void* mtl_dev, const std::string& lib_hash,
                              const std::string& msl_src,
                              mlx::core::MathMode math_mode) {
  auto& st = GlobalState();
  auto it = st.libs.find(lib_hash);
  if (it != st.libs.end()) return it->second;

  void* pool = objc_autoreleasePoolPush();
  void* lib = nullptr;
  void* opts = ObjcAllocInit("MTLCompileOptions");
  if (opts) {
    static SEL sel_responds = sel_registerName("respondsToSelector:");
    static SEL sel_set_math = sel_registerName("setMathMode:");
    static SEL sel_set_fast = sel_registerName("setFastMathEnabled:");
    static SEL sel_set_lang = sel_registerName("setLanguageVersion:");
    // Request Metal 4.0 on macOS 26+ so NAX/MPP headers (<MetalPerformancePrimitives>)
    // compile cleanly instead of failing with undeclared identifier 'mpp'.
    if (__builtin_available(macOS 26.0, *)) {
      if (reinterpret_cast<bool (*)(void*, SEL, SEL)>(objc_msgSend)(
              opts, sel_responds, sel_set_lang)) {
        constexpr unsigned long kMtlLanguageVersion4_0 = 4UL << 16;
        reinterpret_cast<void (*)(void*, SEL, unsigned long)>(objc_msgSend)(
            opts, sel_set_lang, kMtlLanguageVersion4_0);
      }
    }
    const bool has_math_mode =
        reinterpret_cast<bool (*)(void*, SEL, SEL)>(objc_msgSend)(
            opts, sel_responds, sel_set_math);
    if (has_math_mode) {
      reinterpret_cast<void (*)(void*, SEL, long)>(objc_msgSend)(
          opts, sel_set_math, static_cast<long>(math_mode));
    } else {
      const bool fast = (math_mode == mlx::core::MathMode::Fast);
      reinterpret_cast<void (*)(void*, SEL, bool)>(objc_msgSend)(
          opts, sel_set_fast, fast);
    }
    void* ns_src = NSStringFromUtf8(msl_src);
    void* err = nullptr;
    if (ns_src) {
      static SEL sel_new_lib =
          sel_registerName("newLibraryWithSource:options:error:");
      lib = reinterpret_cast<void* (*)(void*, SEL, void*, void*, void**)>(
          objc_msgSend)(mtl_dev, sel_new_lib, ns_src, opts, &err);
      if (!lib && ShaderCacheDebugLog()) {
        std::fprintf(stderr,
                     "[m7-shader-cache] newLibraryWithSource failed: %s\n",
                     NSErrorMessage(err).c_str());
        std::fflush(stderr);
      }
    }
    ObjcRelease(opts);
  }
  objc_autoreleasePoolPop(pool);
  if (lib) {
    st.libs.emplace(lib_hash, lib);  // Retained for process lifetime.
  }
  return lib;
}

void* GetMtlFunctionLocked(void* lib, const std::string& key_hash,
                           const std::string& kernel_name) {
  auto& st = GlobalState();
  auto it = st.funcs.find(key_hash);
  if (it != st.funcs.end()) return it->second;

  void* pool = objc_autoreleasePoolPush();
  void* ns_name = NSStringFromUtf8(kernel_name);
  void* fn = nullptr;
  if (ns_name) {
    static SEL sel_new_fn = sel_registerName("newFunctionWithName:");
    fn = reinterpret_cast<void* (*)(void*, SEL, void*)>(objc_msgSend)(
        lib, sel_new_fn, ns_name);
  }
  objc_autoreleasePoolPop(pool);
  if (fn) {
    st.funcs.emplace(key_hash, fn);
  }
  return fn;
}

bool AtomicWriteBytes(const std::string& final_path, const uint8_t* data,
                      size_t len) {
  const std::string tmp_path = MakeTempPath(final_path);
  const int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (fd < 0) return false;
  size_t off = 0;
  bool ok = true;
  while (off < len) {
    const ssize_t w = ::write(fd, data + off, len - off);
    if (w < 0) {
      if (errno == EINTR) continue;
      ok = false;
      break;
    }
    off += static_cast<size_t>(w);
  }
  if (ok && ::fsync(fd) != 0) ok = false;
  if (::close(fd) != 0) ok = false;
  if (!ok || ::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
    ::unlink(tmp_path.c_str());
    return false;
  }
  return true;
}

bool ReadFileBytes(const std::string& path, std::vector<uint8_t>* out) {
  if (!out) return false;
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) return false;
  struct stat st;
  if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
    ::close(fd);
    return false;
  }
  out->resize(static_cast<size_t>(st.st_size));
  size_t off = 0;
  while (off < out->size()) {
    const ssize_t r = ::read(fd, out->data() + off, out->size() - off);
    if (r < 0) {
      if (errno == EINTR) continue;
      ::close(fd);
      out->clear();
      return false;
    }
    if (r == 0) break;
    off += static_cast<size_t>(r);
  }
  ::close(fd);
  if (off != out->size()) {
    out->clear();
    return false;
  }
  return true;
}

}  // namespace

bool M7ShaderCacheEnabled() {
  return EnvEnabled("METALJAX_SHADER_CACHE");
}

bool M7ShaderCacheLookup(const std::string& key,
                         std::vector<uint8_t>* out_blob) {
  if (!out_blob || key.empty() || !M7ShaderCacheEnabled()) return false;
  const std::string dir = ResolveCacheDirNoMetal();
  if (dir.empty()) return false;
  const std::string path = dir + "/" + Sha256Hex(key) + ".blob";
  if (!FileExistsNonEmpty(path)) return false;

  std::vector<uint8_t> raw;
  if (!ReadFileBytes(path, &raw) || raw.size() < kBlobHeaderBytes) {
    ::unlink(path.c_str());
    GlobalState().corrupt_drops.fetch_add(1, std::memory_order_relaxed);
    return false;
  }
  uint32_t magic = 0, ver = 0, payload_len = 0, stored_crc = 0;
  std::memcpy(&magic, raw.data() + 0, 4);
  std::memcpy(&ver, raw.data() + 4, 4);
  std::memcpy(&payload_len, raw.data() + 8, 4);
  std::memcpy(&stored_crc, raw.data() + 12, 4);
  if (magic != kBlobMagic || ver != kBlobVersion ||
      kBlobHeaderBytes + static_cast<size_t>(payload_len) != raw.size()) {
    ::unlink(path.c_str());
    GlobalState().corrupt_drops.fetch_add(1, std::memory_order_relaxed);
    return false;
  }
  const uint32_t actual_crc =
      Crc32(raw.data() + kBlobHeaderBytes, payload_len);
  if (actual_crc != stored_crc) {
    ::unlink(path.c_str());
    GlobalState().corrupt_drops.fetch_add(1, std::memory_order_relaxed);
    return false;
  }
  out_blob->assign(raw.begin() + static_cast<ptrdiff_t>(kBlobHeaderBytes),
                   raw.end());
  GlobalState().hits.fetch_add(1, std::memory_order_relaxed);
  return true;
}

bool M7ShaderCacheStore(const std::string& key,
                        const std::vector<uint8_t>& blob) {
  if (key.empty() || !M7ShaderCacheEnabled()) return false;
  if (blob.size() > 0x7FFFFFFFu) return false;
  const std::string dir = ResolveCacheDirNoMetal();
  if (dir.empty() || !MkdirP(dir)) return false;

  const uint32_t payload_len = static_cast<uint32_t>(blob.size());
  const uint32_t crc = Crc32(blob.data(), payload_len);
  std::vector<uint8_t> framed(kBlobHeaderBytes + blob.size());
  std::memcpy(framed.data() + 0, &kBlobMagic, 4);
  std::memcpy(framed.data() + 4, &kBlobVersion, 4);
  std::memcpy(framed.data() + 8, &payload_len, 4);
  std::memcpy(framed.data() + 12, &crc, 4);
  if (!blob.empty()) {
    std::memcpy(framed.data() + kBlobHeaderBytes, blob.data(), blob.size());
  }
  const std::string path = dir + "/" + Sha256Hex(key) + ".blob";
  const bool ok = AtomicWriteBytes(path, framed.data(), framed.size());
  if (ok) {
    GlobalState().misses.fetch_add(1, std::memory_order_relaxed);
  }
  return ok;
}

// Persistent MTLBinaryArchive-backed compute pipeline compiler/loader.
// Returns nullptr on disabled cache or any Metal/archive error so callers
// fall back cleanly to MLX's Device::get_library + Device::get_kernel path.
MTL::ComputePipelineState* M7GetOrCompileCachedKernel(
    mlx::core::metal::Device& /*dev*/, const std::string& lib_name,
    const std::string& msl_src, const std::string& kernel_name,
    mlx::core::MathMode math_mode, bool* out_cache_hit) {
  if (out_cache_hit) *out_cache_hit = false;
  if (!M7ShaderCacheEnabled()) return nullptr;

  void* mtl_dev = GetSystemMtlDevice();
  if (!mtl_dev) return nullptr;

  const std::string cache_dir = ResolveCacheDir(mtl_dev);
  if (cache_dir.empty()) return nullptr;

  const std::string dev_name = MtlDeviceName(mtl_dev);
  const std::string os_build = ReadOsBuild();
  const std::string opts_str =
      BuildCompileOptsStr(math_mode, dev_name, os_build);

  std::string key_material;
  key_material.reserve(lib_name.size() + kernel_name.size() + msl_src.size() +
                       opts_str.size() + 4);
  key_material.append(lib_name);
  key_material.push_back('\0');
  key_material.append(kernel_name);
  key_material.push_back('\0');
  key_material.append(msl_src);
  key_material.push_back('\0');
  key_material.append(opts_str);
  const std::string key_hash = Sha256Hex(key_material);

  std::string lib_material;
  lib_material.reserve(lib_name.size() + msl_src.size() + opts_str.size() + 3);
  lib_material.append(lib_name);
  lib_material.push_back('\0');
  lib_material.append(msl_src);
  lib_material.push_back('\0');
  lib_material.append(opts_str);
  const std::string lib_hash = Sha256Hex(lib_material);

  auto& st = GlobalState();
  std::lock_guard<std::mutex> lock(st.mu);
  if (auto it = st.psos.find(key_hash); it != st.psos.end()) {
    if (out_cache_hit) *out_cache_hit = true;
    return static_cast<MTL::ComputePipelineState*>(it->second);
  }

  void* lib = CompileMtlLibraryLocked(mtl_dev, lib_hash, msl_src, math_mode);
  if (!lib) {
    st.fallbacks.fetch_add(1, std::memory_order_relaxed);
    return nullptr;
  }
  void* fn = GetMtlFunctionLocked(lib, key_hash, kernel_name);
  if (!fn) {
    if (ShaderCacheDebugLog()) {
      std::fprintf(stderr,
                   "[m7-shader-cache] newFunctionWithName(%s, %s) returned nil\n",
                   lib_name.c_str(), kernel_name.c_str());
      std::fflush(stderr);
    }
    st.fallbacks.fetch_add(1, std::memory_order_relaxed);
    return nullptr;
  }

  const std::string archive_path = cache_dir + "/" + key_hash + ".metallib.archive";

  static SEL sel_set_url = sel_registerName("setUrl:");
  static SEL sel_new_arch =
      sel_registerName("newBinaryArchiveWithDescriptor:error:");
  static SEL sel_set_fn = sel_registerName("setComputeFunction:");
  static SEL sel_set_archs = sel_registerName("setBinaryArchives:");
  static SEL sel_new_pso_desc = sel_registerName(
      "newComputePipelineStateWithDescriptor:options:reflection:error:");
  static SEL sel_add_fn =
      sel_registerName("addComputePipelineFunctionsWithDescriptor:error:");
  static SEL sel_serialize = sel_registerName("serializeToURL:error:");
  static SEL sel_new_pso_fn =
      sel_registerName("newComputePipelineStateWithFunction:error:");

  void* pool = objc_autoreleasePoolPush();
  void* pso = nullptr;
  bool cache_hit = false;

  // 1) Try loading existing MTLBinaryArchive on disk.
  if (FileExistsNonEmpty(archive_path)) {
    void* arch_desc = ObjcAllocInit("MTLBinaryArchiveDescriptor");
    void* url = NSURLFromFilePath(archive_path);
    void* err = nullptr;
    void* arch = nullptr;
    if (arch_desc && url) {
      reinterpret_cast<void (*)(void*, SEL, void*)>(objc_msgSend)(
          arch_desc, sel_set_url, url);
      arch = reinterpret_cast<void* (*)(void*, SEL, void*, void**)>(
          objc_msgSend)(mtl_dev, sel_new_arch, arch_desc, &err);
    }
    if (arch_desc) ObjcRelease(arch_desc);

    if (arch) {
      void* pdesc = ObjcAllocInit("MTLComputePipelineDescriptor");
      if (pdesc) {
        reinterpret_cast<void (*)(void*, SEL, void*)>(objc_msgSend)(
            pdesc, sel_set_fn, fn);
        void* archs = NSArrayWithOne(arch);
        if (archs) {
          reinterpret_cast<void (*)(void*, SEL, void*)>(objc_msgSend)(
              pdesc, sel_set_archs, archs);
        }
        err = nullptr;
        pso = reinterpret_cast<void* (*)(void*, SEL, void*, unsigned long,
                                         void**, void**)>(objc_msgSend)(
            mtl_dev, sel_new_pso_desc, pdesc,
            kMtlPipelineOptionFailOnBinaryArchiveMiss, nullptr, &err);
        ObjcRelease(pdesc);
      }
      ObjcRelease(arch);
    }

    if (pso) {
      cache_hit = true;
      st.hits.fetch_add(1, std::memory_order_relaxed);
      if (ShaderCacheDebugLog()) {
        std::fprintf(stderr, "[m7-shader-cache] HIT  %s::%s (%s)\n",
                     lib_name.c_str(), kernel_name.c_str(),
                     key_hash.substr(0, 12).c_str());
        std::fflush(stderr);
      }
    } else {
      // Corrupt, truncated, or mismatched archive: delete and recompile live.
      ::unlink(archive_path.c_str());
      st.corrupt_drops.fetch_add(1, std::memory_order_relaxed);
      if (ShaderCacheDebugLog()) {
        std::fprintf(stderr,
                     "[m7-shader-cache] CORRUPT/STALE dropped %s::%s (%s): %s\n",
                     lib_name.c_str(), kernel_name.c_str(),
                     key_hash.substr(0, 12).c_str(),
                     NSErrorMessage(err).c_str());
        std::fflush(stderr);
      }
    }
  }

  // 2) Cache miss: compile into a fresh MTLBinaryArchive, write atomically,
  //    then materialize the PSO from that archive (no double compile).
  if (!pso) {
    st.misses.fetch_add(1, std::memory_order_relaxed);
    void* arch_desc = ObjcAllocInit("MTLBinaryArchiveDescriptor");
    void* err = nullptr;
    void* arch = nullptr;
    if (arch_desc) {
      arch = reinterpret_cast<void* (*)(void*, SEL, void*, void**)>(
          objc_msgSend)(mtl_dev, sel_new_arch, arch_desc, &err);
      ObjcRelease(arch_desc);
    }
    bool added = false;
    void* pdesc = ObjcAllocInit("MTLComputePipelineDescriptor");
    if (arch && pdesc) {
      reinterpret_cast<void (*)(void*, SEL, void*)>(objc_msgSend)(
          pdesc, sel_set_fn, fn);
      err = nullptr;
      added = reinterpret_cast<bool (*)(void*, SEL, void*, void**)>(
          objc_msgSend)(arch, sel_add_fn, pdesc, &err);
      if (added) {
        if (MkdirP(cache_dir)) {
          const std::string tmp_path = MakeTempPath(archive_path);
          void* tmp_url = NSURLFromFilePath(tmp_path);
          void* ser_err = nullptr;
          bool ser_ok = false;
          if (tmp_url) {
            ser_ok = reinterpret_cast<bool (*)(void*, SEL, void*, void**)>(
                objc_msgSend)(arch, sel_serialize, tmp_url, &ser_err);
          }
          if (ser_ok &&
              ::rename(tmp_path.c_str(), archive_path.c_str()) == 0) {
            if (ShaderCacheDebugLog()) {
              std::fprintf(stderr, "[m7-shader-cache] MISS+SAVED %s::%s (%s)\n",
                           lib_name.c_str(), kernel_name.c_str(),
                           key_hash.substr(0, 12).c_str());
              std::fflush(stderr);
            }
          } else {
            ::unlink(tmp_path.c_str());
            if (ShaderCacheDebugLog()) {
              std::fprintf(stderr,
                           "[m7-shader-cache] serialize/rename failed %s::%s: %s\n",
                           lib_name.c_str(), kernel_name.c_str(),
                           NSErrorMessage(ser_err).c_str());
              std::fflush(stderr);
            }
          }
        }
        // Pull PSO directly from the populated in-memory binary archive.
        void* archs = NSArrayWithOne(arch);
        if (archs) {
          reinterpret_cast<void (*)(void*, SEL, void*)>(objc_msgSend)(
              pdesc, sel_set_archs, archs);
        }
        err = nullptr;
        pso = reinterpret_cast<void* (*)(void*, SEL, void*, unsigned long,
                                         void**, void**)>(objc_msgSend)(
            mtl_dev, sel_new_pso_desc, pdesc, 0UL, nullptr, &err);
      } else if (ShaderCacheDebugLog()) {
        std::fprintf(stderr,
                     "[m7-shader-cache] addComputePipelineFunctions failed %s::%s: %s\n",
                     lib_name.c_str(), kernel_name.c_str(),
                     NSErrorMessage(err).c_str());
        std::fflush(stderr);
      }
    }
    if (pdesc) ObjcRelease(pdesc);
    if (arch) ObjcRelease(arch);

    if (!pso) {
      err = nullptr;
      pso = reinterpret_cast<void* (*)(void*, SEL, void*, void**)>(
          objc_msgSend)(mtl_dev, sel_new_pso_fn, fn, &err);
      if (!pso && ShaderCacheDebugLog()) {
        std::fprintf(stderr,
                     "[m7-shader-cache] fallback newComputePipelineState failed %s::%s: %s\n",
                     lib_name.c_str(), kernel_name.c_str(),
                     NSErrorMessage(err).c_str());
        std::fflush(stderr);
      }
    }
  }

  objc_autoreleasePoolPop(pool);

  if (!pso) {
    st.fallbacks.fetch_add(1, std::memory_order_relaxed);
    return nullptr;
  }
  st.psos.emplace(key_hash, pso);  // Retained for process lifetime.
  if (out_cache_hit) *out_cache_hit = cache_hit;
  return static_cast<MTL::ComputePipelineState*>(pso);
}

}  // namespace metaljax
