# Enterprise AI Governance, Risk & Compliance Policy

## High-Stakes Classification (Mandatory Tier 3 Policy)
Queries involving financial auditing, SOX compliance, clinical diagnosis, HIPAA-protected data, legal contract liability, security incident response, or cryptographic key management are classified as high-risk workloads. Under enterprise policy, high-risk queries must be routed to Tier 3 (`gemini-3.1-pro`) with an independent cross-model verification pass before delivery.

## Auditability & Deterministic Tooling
- **Zero Unverified Arithmetic:** Financial ratios, tax calculations, interest compounding, and risk-weighted asset formulas must never rely purely on autoregressive token prediction. They must be evaluated inside a deterministic symbolic/AST math sandbox (SymPy).
- **Telemetry Retention:** Every inference request must log its `request_id`, initial and final tier, escalation reason, token counts, actual USD cost, and confidence score for SOX and SR 11-7 model risk auditability.
- **Ground-Truth Citations:** Claims derived from internal policy documents must be grounded in retrieved knowledge-base chunks with measurable semantic similarity.
