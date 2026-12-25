/**
 * Test the npm package: make js
 *
 * Run the JavaScript examples of the documentation against the Node.js build and compare what each prints
 * with the comments at its end, then check that the web build has the same functions and gives the same scores.
 */
import { deepStrictEqual } from "node:assert";
import { execFileSync } from "node:child_process";
import { mkdirSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";

const examples = join(process.argv[2], "examples");
mkdirSync(examples, { recursive: true });

let failures = 0;
const pages = readdirSync("docs").filter((name) => name.endsWith(".md"));

for (const file of ["js/README.md", ...pages.map((name) => `docs/${name}`)]) {
    const blocks = readFileSync(file, "utf8").matchAll(/^```javascript\n(.*?)^```$/gms);

    for (const [i, [, code]] of [...blocks].entries()) {
        // An example for browsers does not run in Node.js.
        if (code.includes("await init()")) {
            continue;
        }

        const example = join(examples, `${file.replaceAll("/", "-")}-${i + 1}.js`);
        writeFileSync(example, code);

        const lines = code.trimEnd().split("\n");
        const comments = lines.slice(lines.findLastIndex((line) => !line.startsWith("// ")) + 1);
        const expected = comments.map((line) => `${line.slice(3)}\n`).join("");
        const actual = execFileSync("node", [example], { encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] });

        if (expected === "" || actual !== expected) {
            failures += 1;
            console.error(`${file}, example ${i + 1}: expected\n${expected}but got\n${actual}`);
        }
    }
}

const builds = resolve(process.argv[2], "node_modules/evalica");
const node = await import(pathToFileURL(join(builds, "node/evalica.js")));
const web = await import(pathToFileURL(join(builds, "web/evalica.js")));
await web.default({ module_or_path: readFileSync(join(builds, "web/evalica_bg.wasm")) });

const names = Object.keys(node).filter((name) => name !== "default" && name !== "module.exports");
deepStrictEqual(names.filter((name) => !(name in web)), []);

const scores = ({ Winner, bradleyTerry }) =>
    bradleyTerry([0, 1, 0, 1], [1, 2, 2, 0], [Winner.X, Winner.Y, Winner.Draw, Winner.X], 3).scores;
deepStrictEqual(scores(web), scores(node));

process.exitCode = failures > 0 ? 1 : 0;
