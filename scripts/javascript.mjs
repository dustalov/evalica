/**
 * Run the JavaScript examples of the documentation against a Node.js build of the package
 * and compare what each prints with the comments at its end: make js
 */
import { execFileSync } from "node:child_process";
import { mkdirSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";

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

process.exitCode = failures > 0 ? 1 : 0;
