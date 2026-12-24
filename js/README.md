# Evalica

Rankings, leaderboards and inter-rater reliability from [Evalica](https://github.com/dustalov/evalica), compiled from Rust to WebAssembly. The functions take items as indices from 0, which `indexing` makes of names, and the options as an object. The package has TypeScript types.

```console
$ npm install evalica
```

In Node.js:

```javascript
const { Winner, bradleyTerry, indexing } = require("evalica");

const { xs, ys, index } = indexing(["pizza", "burger", "pizza", "burger"], ["burger", "sushi", "sushi", "pizza"]);
const winners = [Winner.X, Winner.Y, Winner.Draw, Winner.X];
const result = bradleyTerry(xs, ys, winners, index.length, { tieWeight: 0.5 });

result.elements.forEach((element, i) => console.log(index[element], result.scores[i].toFixed(3)));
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
