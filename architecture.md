# Pulvan Auditar Architecture

Pulvan Auditar is designed to keep model decisions and explanations close to the application while minimizing the data surface shared with external systems.

## Sidecar pattern

The application uses a sidecar-style architecture where core decision logic and observability live alongside the primary service rather than inside the main credit decision flow.

In this design, the API and decision model continue to process requests. A sidecar component handles supporting capabilities such as report generation, SHAP explanations, and drift detection. This separation allows the main service to remain streamlined and focused on inference, while the sidecar can be scaled, updated, and audited independently.

For an investor, this means the product can evolve without touching the core approval engine. New compliance, reporting, or audit features can be deployed as sidecars, reducing risk and accelerating delivery.

## Data privacy model

Data privacy is treated as a first-class constraint. Raw applicant values are stored only in the local decision store and are not shared directly with external report consumers.

Explanations and reports are generated from the stored decision record, and the sidecar produces a PDF or narrative summary rather than exporting a raw dataset. This keeps the sensitive input data contained while still enabling transparency for auditors and reviewers.

By isolating the audit and reporting path, the system also limits the number of services that need access to the full decision context. Any external integration can be given summaries or drift signals rather than the underlying raw applicant features.

## Investor-facing benefits

- Reduced compliance risk: audit data is generated locally and can be contained in a secure sidecar boundary.
- Faster iteration: the sidecar can be extended for reporting, monitoring, and drift detection without changing the core decision model.
- Clear separation of responsibilities: the main service handles inference, the sidecar handles explainability and data stewardship.
