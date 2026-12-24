# Open-source software

These are direct project dependencies identified in the [Python requirements](../backend/requirements-tested.txt), [frontend manifest](../frontend/package.json) and linked implementation. Ownership follows GitHub namespaces. No upstream repository was cloned. Use of a package does not establish copying of its source or consultation of its papers.

| Repository | Owner | License record | Role in FIRELINE |
|---|---|---|---|
| [scikit-learn/scikit-learn](https://github.com/scikit-learn/scikit-learn) | scikit-learn | [BSD-3-Clause](https://github.com/scikit-learn/scikit-learn/blob/main/COPYING) | Classification, imputation and scaling in both propagation trainers. See the [ensemble guide](https://scikit-learn.org/stable/modules/ensemble.html) for native missing values. |
| [scipy/scipy](https://github.com/scipy/scipy) | scipy | [BSD-3-Clause](https://github.com/scipy/scipy/blob/main/LICENSE.txt) | Shortest paths and joint linear assignment in organizer containment. |
| [numpy/numpy](https://github.com/numpy/numpy) | numpy | [BSD-3-Clause and additional notices](https://github.com/numpy/numpy/blob/main/LICENSE.txt) | Array operations for masks, weather and stochastic draws. |
| [pandas-dev/pandas](https://github.com/pandas-dev/pandas) | pandas-dev | [BSD-3-Clause](https://github.com/pandas-dev/pandas/blob/main/LICENSE) | Tabular packet filtering, scenario splits and deduplication. |
| [mrdoob/three.js](https://github.com/mrdoob/three.js) | mrdoob | [MIT](https://github.com/mrdoob/three.js/blob/dev/LICENSE) | WebGL terrain geometry, materials and rendering through React Three Fiber. |
| [fastapi/fastapi](https://github.com/fastapi/fastapi) | fastapi | [MIT](https://github.com/fastapi/fastapi/blob/master/LICENSE) | HTTP routes and dashboard API integration. |
| [facebook/react](https://github.com/facebook/react) | facebook | [MIT](https://github.com/react/react/blob/main/LICENSE) | Component state, controls and regional panels. |

GitHub returned the license contents for all seven. NumPy carries additional bundled notices and the API returned NOASSERTION for the combined document. Its principal license was read directly. These default-branch links may evolve. The [lockfile](../frontend/package-lock.json) identifies the frontend dependency versions.
