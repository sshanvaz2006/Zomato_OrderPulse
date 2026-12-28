# Fictional integrated investigation

Run from the project root:

python -m scripts.demo_evaluator_walkthrough --with-integrated-investigation

This optional demo uses a preliminary local model, a fabricated timeline, and fictional unverified policies. It executes no action and creates no support ticket.

It requires the local artifacts/models/preliminary_chronological_v1 artifact and cached multilingual sentence-transformer weights. These are not included in the development Git archive.

A fresh installation and independent model rebuild have not been confirmed. Calibration is inadequate; risk bands are illustrative. Do not use these outputs for real decisions.

This is not a live LLM agent. The PRD risk and resolution routes remain unavailable.

## Scripted tool-loop demonstration

Run: python -m scripts.demo_scripted_tool_loop

A fixed script, not an LLM, requests three tools through the model loop.
The local model and cached embedding weights are required. Fictional
policies are unverified, so screening records a simulated fallback.
No credit, real action or support ticket is created. The temporary
simulation ledger is deleted when the demonstration ends.
