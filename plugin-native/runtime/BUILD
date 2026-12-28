# The metaljax executor runtime -- FORKED from metaljax/native at 6c2bb5e
# (P8.5), per Oleg's freeze decision: the Stage 1 implementation is no longer
# modified, so `native/` is frozen with it and every pure-native runtime
# change from P9 on lands HERE and only here.  Backporting a fix to
# `native/` is an explicit decision (it re-opens the Stage 1 battery), not a
# reflex.  History before the fork point is shared; `git log native/<file>`
# is this tree's archaeology.
#
# The two nanobind translation units (`bindings.cc`, `metaljax_native.cc`)
# stayed behind with Stage 1 -- program.h names no Python, and keeping it
# that way is what this package's build enforces.
#
# `srcs` is spelled out rather than globbed on purpose, in native/build.sh's
# order (which no longer compiles these copies -- it compiles the frozen
# originals for the Stage 1 extension).

load("@rules_cc//cc:cc_library.bzl", "cc_library")

package(default_visibility = ["//visibility:public"])

licenses(["notice"])

cc_library(
    name = "runtime",
    srcs = [
        "compile.cc",
        "config.cc",
        "control.cc",
        "dtypes.cc",
        "emits.cc",
        "evo_attention.cc",
        "evo_post_op.cc",
        "evo_trunk_bwd.cc",
        "evo_trunk_fwd.cc",
        "evo_trunk_metal.cc",
        "evo_trunk_msa_bwd.cc",
        "flash_tri_attn.cc",
        "gdn.cc",
        "haiku_ln.cc",
        "host.cc",
        "host_callback.cc",
        "host_lapack.cc",
        "ipa_metal.cc",
        "m4_dropout.cc",
        "m4_tape_policy.cc",
        "m4_trimul_post.cc",
        "m5_triattn_post.cc",
        "m7_direct_encoder.cc",
        "m7_monomer_epilogue.cc",
        "m7_nreal_compact.cc",
        "m7_shader_cache.cc",
        "m7_tape_arena.cc",
        "m8_rng_pack.cc",
        "m8_triattn_prep.cc",
        "m10_triattn_bwd.cc",
        "memory.cc",
        "mla.cc",
        "msl.cc",
        "ops_conv.cc",
        "ops_elementwise.cc",
        "ops_index.cc",
        "ops_linalg.cc",
        "ops_reduce.cc",
        "ops_rng.cc",
        "ops_shape.cc",
        "pair_transition.cc",
        "program.cc",
        "runtime.cc",
        "struct_module_metal.cc",
        "template_pair_stack.cc",
        "threefry.cc",
        "tri_mul.cc",
    ],
    hdrs = [
        "gdn.h",
        "evo_attention.h",
        "evo_post_op.h",
        "evo_trunk_metal.h",
        "evo_trunk_tape.h",
        "flash_tri_attn.h",
        "haiku_ln.h",
        "host_callback.h",
        "host_lapack.h",
        "ipa_metal.h",
        "m4_hooks.h",
        "m5_hooks.h",
        "m6_hooks.h",
        "m7_hooks.h",
        "m8_hooks.h",
        "m9_hooks.h",
        "m10_hooks.h",
        "m10_triattn_bwd.h",
        "mla.h",
        "mlx_metal_encoder.h",
        "msl.h",
        "pair_transition.h",
        "program.h",
        "struct_module_metal.h",
        "template_pair_stack.h",
        "threefry.h",
        "tri_mul.h",
    ],
    copts = [
        # MLX's half/bfloat16 headers declare a copy constructor without a
        # copy assignment and default the comparison operators; both are
        # noisy under XLA's warning set and neither is ours to fix.
        "-Wno-deprecated-copy",
        "-Wno-c++20-extensions",
        # Accelerate's modern (LAPACK 3.9.1) prototypes rather than the frozen
        # 3.2.1 legacy set; 32-bit LAPACK integers, which is the framework's
        # default interface -- see the header comment in host_lapack.cc for why
        # ILP64 buys nothing here.
        "-DACCELERATE_NEW_LAPACK",
    ],
    includes = ["."],
    # LAPACK/BLAS for the host linalg family (P9).  Framework, not a
    # standalone library: macOS has no liblapack of its own.
    linkopts = [
        "-framework",
        "Accelerate",
    ],
    # The plugin dylib's link forces every object in (symbol-collision
    # trouble between the runtime, libmlx and XLA's static LLVM/absl must be
    # a build failure, not a phase-3 mystery), and the gil-free test's
    # opcode-by-name lookups need the registry even before anything calls it.
    alwayslink = 1,
    deps = ["@mlx"],
)
