# Interview guide

## One-minute overview
Random forest fault classification on explicitly synthetic machine telemetry, with machine-level held-out validation to avoid leakage across the same machine. The system is organized around seeded sensor generator → group-aware train/test split → random forest → confusion matrix and classification report. Testing is focused on observable behavior and boundary conditions. Synthetic labels and features are intentionally correlated; performance does not imply actual industrial fault detection. No remaining useful life prediction.

## Discussion questions
- Why split by machine rather than row? Avoid shared machine-specific patterns crossing the split.
- Why balanced weights? Faults are less common.
- What is recall? Fraction of true faults detected.
