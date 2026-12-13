# MediBELL

### Experimental Privacy-Aware Federated Learning and Blockchain-Based Contribution Provenance

MediBELL is a research implementation combining a four-client Federated Gaussian Naive Bayes (DP-GNB) experiment with a Hyperledger Fabric chaincode module for recording organizational membership, training-round metadata, model records, and contribution commitments.

The repository contains:

- A Python experiment pipeline with local, centralized-reference, and federated DP-GNB evaluations.
- Four JSON datasets loaded as four logical clients.
- An analytic Gaussian mechanism for privatizing model sufficient statistics.
- A basic sequential privacy accountant.
- Go chaincode for hospital membership workflows and ledger-backed provenance records.
- Go and Python test source files.

**Research scope:** The Python experiment and Fabric chaincode are separate components. The main Python experiment does not demonstrate an automated network connection submitting its contribution files to Fabric. Results are experimental or code-level observations, not formal guarantees, clinical validation, or production-readiness claims.

---

## Contents

- Research objective
- Implemented components
- DP-GNB experiment workflow
- Privacy mechanism and accounting
- Datasets
- Hyperledger Fabric chaincode
- Contribution and model integrity
- Repository layout
- Testing
- Python experiment setup
- Limitations

## Research objective

Healthcare collaboration can require model development across data holders that do not want to pool their original records centrally.

MediBELL explores two complementary components:

1. **Collaborative model experimentation:** Each logical client loads its own dataset, creates a local train/test split, computes local model statistics, and contributes privacy-protected sufficient statistics to a simulated federated aggregator.
2. **Permissioned-ledger provenance:** Fabric chaincode represents hospital membership approval and records training-round, contribution, and model metadata under Fabric client identities.

The project is intended for research and experimental evaluation. It is not a clinical decision-support product.

## Implemented components

| Area | Implementation |
|---|---|
| Dataset loading | Four client-specific JSON files with schema and value validation |
| Train/test preparation | Independent stratified 80/20 splits |
| Feature processing | Clipping/normalization of four numeric features and one-hot gender encoding |
| Federated model | Four-client Gaussian Naive Bayes sufficient-statistics aggregation |
| Privacy mechanism | Analytic Gaussian noise applied to a joint statistics vector |
| Privacy accounting | Basic sequential composition |
| Evaluation | Local, centralized-reference, and federated DP-GNB comparisons |
| Contribution integrity | Canonical JSON, SHA-256 commitments, manifest, and read-back checks |
| Fabric membership | Request, approval, and activation workflow |
| Fabric audit records | Training rounds, contribution commitments, model metadata, and selected ledger history queries |

These describe source-code functionality. They do not imply that every component has been validated together in one end-to-end deployment.

## DP-GNB experiment workflow

The main experiment is implemented in `federated/dp_fl/experiment.py`.

It runs three comparisons:

1. **Local non-private GNB:** A separate Gaussian Naive Bayes model is trained and evaluated for each client.
2. **Centralized non-private reference:** Client training records are pooled in memory to create a centralized comparison baseline. This is a simulation benchmark, not the privacy-preserving federated path.
3. **Federated DP-GNB:** Each client computes class counts, feature sums, and squared-feature sums locally. The client privatizes these statistics; the server aggregates the protected statistics and constructs a global Gaussian Naive Bayes model.

Each client's dataset is split independently using stratification on `health_event`, a test fraction of 0.20, and split seed 42.

Evaluation includes:

- Accuracy
- Macro precision
- Macro recall
- Macro F1
- Weighted F1
- Confusion matrix
- Classification report

### Experiment architecture

```mermaid
flowchart TD
    A["Four JSON client datasets"] --> B["Validate and load each client"]
    B --> C["Independent stratified 80/20 splits"]
    C --> D["Local non-private GNB baseline"]
    C --> E["Centralized non-private reference"]
    C --> F["Client-side GNB sufficient statistics"]
    F --> G["Joint analytic Gaussian mechanism"]
    G --> H["Protected client contributions"]
    H --> I["Federated aggregation"]
    I --> J["Global DP-GNB model"]
    J --> K["Per-client and pooled evaluation"]
    H --> L["Canonical JSON and SHA-256 manifest"]
    J --> M["Versioned model artifact"]
```

This diagram describes the Python experiment. Fabric chaincode is a separate repository component.

## Privacy mechanism and accounting

The implementation in `federated/dp_fl/privacy.py` uses `diffprivlib`'s `GaussianAnalytic` mechanism.

The code:

- Assumes record-level add/remove adjacency.
- Clips and normalizes configured features to [0, 1].
- Packs class counts, feature sums, and squared-feature sums into one joint vector.
- Uses the implemented L2 sensitivity expression `sqrt(1 + 2d)`, where `d` is the number of released features.
- Calibrates Gaussian noise using the analytic Gaussian mechanism.
- Uses OS-backed randomness configuration (`random_state=None`).

Default experiment parameters:

| Parameter | Value |
|---|---:|
| Per-client epsilon | 1.0 |
| Per-client delta | 0.00001 |
| Logical clients | 4 |
| Experiment round | 1 |

### Accounting implemented

`privacy_accountant.py` implements basic composition:

- Epsilon and delta are summed across releases for each client.
- The experiment uses `disjoint_clients=False`.
- Consequently, the accountant uses conservative sequential composition across clients.
- Accountant state is instantiated for an experiment execution and is not persisted across separate program executions.

For one release per client using the defaults, the conservative cross-client bound within that execution is:

- Global epsilon bound: 4.0
- Global delta bound: 0.00004

Repeated executions or future releases must be accounted for across the complete data-release history before reporting an overall privacy budget.

The implementation and its assumptions should be independently reviewed before using its outputs as a formal privacy claim. This README does not claim an externally certified or formally audited differential-privacy guarantee.

## Datasets

Four JSON files are included under `datasets/`.

| File | Filename label | Records |
|---|---|---:|
| `dataset_1_rf_gaussian.json` | RF / Gaussian | 80,000 |
| `dataset_2_rf_laplace.json` | RF / Laplace | 80,000 |
| `dataset_3_lr_gaussian.json` | LR / Gaussian | 80,000 |
| `dataset_4_lr_laplace.json` | LR / Laplace | 80,000 |
| **Total** | **4 files** | **320,000** |

Inspected record fields:

- `glucose_level`
- `stress_level`
- `heart_rate`
- `blood_pressure_systolic`
- `health_event`
- `gender`

The loader maps these files to `client_1` through `client_4`.

The RF/LR and Gaussian/Laplace strings are filename labels. The main `experiment.py` pipeline loads all four files as client datasets for its GNB experiment; it does not execute Random Forest or Logistic Regression based on those filename labels.

Dataset provenance, collection methodology, and clinical representativeness are not sufficiently documented in the repository to make claims about real-world patient populations.

## Hyperledger Fabric chaincode

The Go module is located at:

`blockchain/network/medibell-network/chaincode/medibell-audit/`

### Identity checks

The chaincode obtains the caller's Fabric client identity and MSP ID.

The organization-admin helper checks whether the caller certificate's Organizational Unit contains `admin`, case-insensitively.

Operations using the registered-hospital helper also validate the corresponding hospital record in ledger state.

This is application-level chaincode logic. Effective authorization also depends on Fabric identity issuance, MSP configuration, network policies, and the transaction path.

### Membership workflow

The membership contract implements:

- `RequestMembership`: creates a pending request using the caller's MSP identity.
- `ApproveMembership`: records an approval from an existing registered hospital administrator.
- `ActivateMembership`: requires at least two distinct, still-registered approving MSPs. The activating administrator must be one of those approvers.
- `GetMembershipRequest`: retrieves a membership request.

Direct `RegisterHospital` registration is disabled in the inspected chaincode; the membership workflow is the intended registration path.

The two-approver quorum is an application-level chaincode rule, separate from Fabric's endorsement policy.

### Training-round records

`CreateTrainingRound` records:

- Round identifier
- Participant MSPs
- Epsilon and delta
- Mechanism label
- Status
- Submitting MSP
- Transaction ID
- Timestamp

It validates participant records and requires the submitting organization to be among the participants.

It records metadata; it does not execute Python training or the privacy mechanism.

### Contribution records

`SubmitContribution` records a contribution hash commitment and associated metadata.

The implementation checks:

- Configured client-to-MSP mapping
- Registered-hospital identity
- Round status
- Participant membership
- Digest format
- Privacy-parameter consistency with the round

The chaincode stores commitment and provenance fields, not raw contribution statistics.

### Model registry and history

- `RegisterModel` records model ID, version, SHA-256 digest, round reference, privacy metadata, submitter, transaction ID, and timestamp.
- `GetModel` retrieves a model record.
- `VerifyModel` compares a caller-supplied candidate digest with the digest stored in the ledger.
- `GetTrainingRound` and `GetHospital` retrieve their respective records.
- `GetHistory` supports `HOSPITAL_`, `ROUND_`, `MODEL_`, and `MEMBERSHIP_` key prefixes in the inspected implementation.

Digest comparison is not the same as independently hashing a file inside chaincode. The application must compute the candidate file or payload digest before submitting it for comparison.

## Contribution and model integrity

The Python experiment includes:

- Deterministic canonical JSON serialization of client contributions.
- SHA-256 digests over the serialized bytes.
- Run-specific contribution storage with restrictive file permissions.
- Manifest generation and read-back hash checks.
- A versioned JSON model artifact with schema and model-parameter validation.
- SHA-256 calculation over the saved model artifact bytes.

The Fabric chaincode separately accepts contribution and model digest commitments.

The current experiment entry point does not automatically call Fabric to submit those commitments. Python persistence/read-back checks and ledger-side digest comparisons are distinct operations.

## Repository layout

```text
.
├── README.md
├── datasets/
│   ├── dataset_1_rf_gaussian.json
│   ├── dataset_2_rf_laplace.json
│   ├── dataset_3_lr_gaussian.json
│   └── dataset_4_lr_laplace.json
├── federated/
│   └── dp_fl/
│       ├── audit_datasets.py
│       ├── client.py
│       ├── config.py
│       ├── data_partition.py
│       ├── dp_statistical_experiment.py
│       ├── evaluation.py
│       ├── experiment.py
│       ├── fedavg.py
│       ├── federated_client.py
│       ├── federated_server.py
│       ├── gaussian_nb.py
│       ├── hospital_data_loader.py
│       ├── model_artifact.py
│       ├── preprocessing.py
│       ├── privacy.py
│       ├── privacy_accountant.py
│       ├── privacy_utility_experiment.py
│       ├── repeated_privacy_utility_experiment.py
│       └── test_*.py
└── blockchain/
    └── network/
        └── medibell-network/
            └── chaincode/
                └── medibell-audit/
                    ├── chaincode.go
                    ├── membership.go
                    ├── contribution.go
                    ├── chaincode_test.go
                    ├── contribution_test.go
                    ├── go.mod
                    └── go.sum
```

This is a high-level guide to principal tracked components, not a complete file listing.

## Run the chaincode tests

Docker and Go 1.23 are used in the recorded chaincode test procedure.

From the repository root:

```bash
docker run --rm \
  -v "$PWD/blockchain/network/medibell-network/chaincode/medibell-audit:/app" \
  -w /app \
  golang:1.23 \
  go test ./... -count=1
```

Run static analysis:

```bash
docker run --rm \
  -v "$PWD/blockchain/network/medibell-network/chaincode/medibell-audit:/app" \
  -w /app \
  golang:1.23 \
  go vet ./...
```

These commands test or analyze the Go chaincode module. They do not execute the Python DP-GNB experiment or a live Fabric network deployment.

## Python experiment setup

The main experiment entry point is:

`federated/dp_fl/experiment.py`

The repository currently does not include a pinned Python dependency manifest. The experiment imports NumPy, pandas, scikit-learn, and diffprivlib.

Create an isolated Python environment and install compatible versions of those packages before attempting to run it.

From the repository root:

```bash
python federated/dp_fl/experiment.py
```

The experiment expects the four JSON files under the repository-level `datasets/` directory.

Run outputs are written under:

`federated/dp_fl/results/runs/`

A successful run should be checked from its actual terminal output and generated metrics/artifacts. No Python experiment pass result or model-performance score is asserted here.

## Experimental interpretation and limitations

1. **Logical clients are not independent hospitals.** The four-client Python experiment runs within one application process. It does not establish four independently administered hospital deployments.
2. **Centralized baseline is intentionally non-private.** It pools client training data in memory for comparison and is not the federated privacy-preserving path.
3. **Privacy accounting is execution-scoped.** The current accountant uses basic composition and does not persist release history across separate executions.
4. **Dataset provenance is incomplete.** Record counts and schema have been inspected, but source provenance and clinical representativeness are not established in the repository.
5. **Python and Fabric are separate components.** The codebase contains both, but the main Python experiment does not automatically submit its artifacts to Fabric.
6. **Digest checks have defined boundaries.** Python code hashes locally persisted bytes; chaincode compares submitted digests with ledger values. A ledger comparison alone does not prove the contents of an arbitrary file.
7. **Test evidence has limited scope.** Go tests cover the chaincode module. Python test files are present, but this README does not claim that the complete Python test suite or end-to-end workflow has passed.
8. **No clinical or production claim.** The project is not presented here as clinically validated, independently security-audited, or production-ready.

MediBELL should therefore be read as an experimental research codebase combining a DP-GNB simulation and a Fabric-based provenance contract—not as a finished healthcare deployment.

## Research direction

Further work can focus on:

- Reproducible Python dependency and experiment environments.
- Repeated-run privacy accounting with persistent release history.
- Independent review of feature bounds, sensitivity assumptions, and the full privacy-release protocol.
- Executable integration between Python contribution generation and Fabric transactions.
- Reproducible Fabric network deployment instructions and multi-organization testing.
- Dataset source documentation and stronger experimental reporting.
- Additional Python and chaincode test execution with recorded results.
