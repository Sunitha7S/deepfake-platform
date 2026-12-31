# German market gap analysis — deepfake-platform

What Berlin Werkstudent and junior full-time AI/ML/CV adverts ask for
(checked December 2026 against live postings: Siemens Energy/Omterra CV
Werkstudent Berlin, Cyber Insight AI Developer Werkstudent, Deutsche Bahn
object-detection Werkstudent, Berlin part-time CV AI Engineer), and where
this repository stands against each requirement.

Recurring requirements: very good Python, Git + Linux, OpenCV, PyTorch,
Docker/MLOps basics, tests, REST APIs/FastAPI, SQL/PostgreSQL, CI/CD,
model versioning, evaluation, communication in English (German a plus).

| Requirement | Werkstudent | Junior full-time | This repo before | After this branch |
|---|---|---|---|---|
| Python, Git, Linux | must | must | strong | unchanged |
| OpenCV | must (CV roles) | must | Haar detection, preprocessing | unchanged |
| PyTorch / trained model | practical experience | must | **stub only — biggest gap** | ONNX serving seam + trainable baseline; trained deep model still pending dataset access |
| FastAPI / REST | expected | must | built, rate-limited, SSE | unchanged |
| Docker | basics | expected | **missing** | Dockerfile + compose (API+worker) |
| Tests / CI | expected | must | 1,486 tests, CI | + backend/baseline tests |
| Model evaluation | interest | must | tooling, no real-data metrics | baseline train/eval script with traced report; real metrics pending licensed data |
| Reproducibility | structured work | must | version identity, locked deps | weights SHA-256 verification |
| Frontend/demo | nice | expected | **missing** | minimal upload page |
| SQL / PostgreSQL | advantageous | expected | SQLite queue only | still a gap — belongs in a data project, not forced here |
| MLflow/DVC | advantageous | nice | run-record design | still open |

Honest bottom line: the engineering evidence was already Werkstudent-grade;
the missing piece a hiring manager would probe is "where is the model?".
This branch closes the serving seam and the training/evaluation path. A
trained model with real held-out metrics still depends on dataset access
(FaceForensics++/Celeb-DF terms in DATA_AND_WEIGHT_LICENSES.md) and is not
claimed here.
