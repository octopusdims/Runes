# Low-precision storage conversions

The portable conversion layer represents binary16 (FP16) and bfloat16 as
sixteen encoded bits inside a `uint32_t` DSL value. It does not introduce a
native sixteen-bit IR scalar or change the existing buffer/value ABI. Arithmetic
continues to use FP32. Higher layers such as Ansuz can pack two encodings per
word, give each output word a single writer, and explicitly convert at tensor
boundaries.

```cpp
#include <runes/dsl/precision.hpp>
// During kernel/Callable recording:
auto encoded = runes::dsl::fp16_bits(value); // Float -> UInt, low sixteen bits
auto decoded = runes::dsl::fp16_value(encoded); // UInt -> Float
```

`bf16_bits` and `bf16_value` provide the same interfaces for bfloat16. Decoders
ignore the upper sixteen input bits. All four helpers expand into ordinary
integer IR, control flow and bitcasts. They need no optional native arithmetic
or storage capability, and existing compiler/cache semantics apply to their
expanded IR.

Host conversions are available independently of the DSL:

```cpp
#include <runes/math/precision.hpp>
auto encoded = runes::precision::encode_f16(value); // float -> uint16_t
auto decoded = runes::precision::decode_f16(encoded); // uint16_t -> float
```

`encode_bf16` / `decode_bf16` are also `constexpr` and `noexcept`. These host
functions are useful for explicit constant construction and serialization;
kernel execution never calls host conversion functions or reads tensors back.

## Numeric contract

- Narrowing rounds to nearest, with ties to even, independently of host
  rounding mode and compiler fast-math settings.
- Signed zeros and infinities are preserved. Finite overflow rounds to the
  signed infinity at the normal nearest-even overflow boundary.
- Representable subnormals are preserved. Values smaller than half the minimum
  subnormal round to signed zero; the exact half-way case also rounds to zero.
- NaNs become a positive canonical quiet NaN: FP16 `0x7e00`, BF16 `0x7fc0`,
  FP32 `0x7fc00000`. NaN payload, sign and signaling state are not preserved.
- Widening finite values is exact. Subsequent FP32 arithmetic follows the
  selected backend's FP32 behavior; conversion guarantees do not redefine its
  arithmetic underflow or reassociation rules.

Strict conversion uses only integer-bit decisions, including guarded shift
counts and subnormal normalization. Hardware half instructions are separate
capability-gated candidates and are not selected by these helpers.

Round-to-nearest-even is also an explicit conversion mode in the
[CUDA half API](https://docs.nvidia.com/cuda/cuda-math-api/cuda_math_api/group__CUDA__MATH____HALF__MISC.html).
The independent distinction between storage representation and arithmetic can
also be inspected in PyTorch's [Half](https://github.com/pytorch/pytorch/blob/main/c10/util/Half.h)
and [BFloat16](https://github.com/pytorch/pytorch/blob/main/c10/util/BFloat16.h)
utilities. These references inform the design; their NaN policies and native
implementation details are not an equivalence promise for Runes.

## Validation

`runes-precision-tests` uses a test-only numeric oracle that enumerates format
values and chooses the nearest value by distance, independently of production
bit manipulations. It checks all 65,536 encodings per format for host/device
widening and canonical roundtrip; host narrowing tests every adjacent-value
midpoint and neighboring FP32 values, for both signs. Device narrowing adds a
fixed sample of midpoints, exceptional values and xorshift-generated bit patterns,
with fast math both disabled and enabled. Backend acceptance is tracked with the
M5 native evidence; compiling generated source alone is not a device result.
