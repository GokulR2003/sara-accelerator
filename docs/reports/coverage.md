# Functional Coverage

Measured over the vectors actually simulated, per spec section 6.5.
Bins are counted by reading back the emitted `.hex` files, so this
describes what the DUT really saw rather than what the generator
intended.

| Axis | Hit | Total | Missing |
|---|---|---|---|
| precision mode | 3 | 3 | none |
| operand signs | 5 | 5 | none |
| zero density | 5 | 5 | none |
| saturation | 3 | 3 | none |
| K length | 5 | 5 | none |
| gating | 2 | 2 | none |
| mode transition | 6 | 6 | none |

**Overall: 29/29 bins = 100.0%**

> Meets the 90% definition-of-done gate.
