# Replay fixtures

Real MIT-licensed apps packaged as Git bundles, each with branches built to collide (or not) when merged. The
factory tests replay them end to end.

| Archive | App (upstream, MIT) | Contents |
|---|---|---|
| `typescript-evidence.tar.gz` | [alan2207/bulletproof-react](https://github.com/alan2207/bulletproof-react) (`apps/react-vite`), base `4eeac27` | `mit-adoption/artifacts/application.bundle`, branches `work/a..g` |
| `python-evidence.tar.gz` | [fastapi/full-stack-fastapi-template](https://github.com/fastapi/full-stack-fastapi-template) (backend) | `python-mit-adoption/artifacts/*.bundle`, branches `work/a..h` |
| `go-evidence.tar.gz` | [gothinkster/golang-gin-realworld-example-app](https://github.com/gothinkster/golang-gin-realworld-example-app) at `de2be2a` | `go-evidence/application.bundle` (branches `work/a..l`) and `go-evidence/oracle.json`, the expected collisions and controls |

Each app keeps its upstream `LICENSE` in the bundled tree; the TypeScript and Python archives carry a copy beside
the bundle too. The apps' copyrights stay with their authors.
