# Evalica

Rankings, leaderboards and inter-rater reliability from [Evalica](https://github.com/dustalov/evalica), compiled from Rust to WebAssembly. The functions take items as indices from 0 and winners as `1` when X won, `2` when Y won, and `0` for a draw.

```console
$ npm install evalica
```

In Node.js:

```javascript
const { bradleyTerry } = require("evalica");

const items = ["pizza", "burger", "sushi"];
const result = bradleyTerry([0, 1, 0, 1], [1, 2, 2, 0], [1, 2, 0, 1], items.length);

result.elements.forEach((element, i) => console.log(items[element], result.scores[i].toFixed(3)));
// pizza 0.855
// burger 0.558
// sushi 2.096
```

In a browser, or with a bundler, load the module once first:

```javascript
import init, { bradleyTerry } from "evalica";

await init();
```

See the [documentation](https://evalica.readthedocs.io/latest/languages.html) for more examples and [jsDocs.io](https://www.jsdocs.io/package/evalica) for the full API.
