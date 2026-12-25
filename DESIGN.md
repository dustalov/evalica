# Design Principles

Evalica is used for high-stakes decision making, so correctness comes first: we prefer correctness and clarity over wit and universality. Every other principle follows from this one.

## What goes in

1. **Wrap what people already use, tastefully.** Add a new function only for a widely used method, and prefer an option on an existing function to a new one. Don't wrap what the host language's ecosystem already offers when the wrapper would be trivial; show how to use it in the docs instead.

2. **Know what it is not.** Evalica computes rankings, agreement and their uncertainty. It does not plot, store results, call models or run evaluations; those belong to other tools, which Evalica works alongside. The command-line tool, the web app and the examples are thin shells around the library and may read files and draw.

3. **Follow, don't invent.** Evalica is not the place for new statistics. Every estimator, test, interval, correction, edge case and fallback follows a paper or an established package exactly, and only for the case that the source covers. We do not extend a method to other data, join methods that no source joins, or tune a constant until a simulation looks right. A simulation checks the code and shows the limits of a method; it is not a source. An idea of our own needs a published paper before it comes here. If the sources disagree, the docs explain the choice.

4. **Reasonable over perfect.** Prefer the standard procedure that a competent reader already knows, with its limits stated: means, counting, maximum likelihood, the bootstrap, closed forms. Every method fails somewhere, and one correction calls for the next. So where a method fails, first say so in the docs, then warn, then refuse to answer, and correct only if the correction is published for that very case, is common practice, and is worth the clear answers and the code that it costs. The threshold of a warning may be a rule of thumb, if the docs call it one; a result may not rest on one. Nothing Bayesian until it can be offered just as simply.

5. **One function answers one question.** The first line of its documentation says what it computes. An option may refine the question, but not change it.

6. **No I/O in the library.** Data in memory goes in; immutable results with every value labelled come out, in the host language's usual data structures. Converting the output of other tools is documented, not coded.

7. **One kind of answer for uncertainty.** Whatever produced the scores, they end up as the same kind of leaderboard, with rank intervals.

## How it behaves

8. **Invalid input is rejected up front; nothing fails mid-computation.** Problems that can be checked up front, such as bad weights, disconnected comparisons or overflow, raise a named error before any work starts. Trivial numerical issues are fixed inside the computation, for example with stable formulas and rescaling. Resampling is the one exception: a resample whose estimate is undefined is left out, counted and reported, never patched.

9. **No silent swallowing, and missing is never a number.** No placeholder values and no made-up scores: a model without data is reported as such, not given a score. Assumptions that cannot be checked up front, such as enough clusters or a random human sample, are documented and warned about when they look violated; an iterative solver that stops before converging says so.

10. **The same API and errors in every language.** Every binding offers the same functions and options with the same defaults, and treats edge cases the same way. Each error has one name, used in every language and mapped onto that language's own conventions. Until a method reaches the Rust core, only Python has it.

11. **Reproducible.** With the same solver, the same input and an explicit seed give the same output on every run; across languages and platforms, the same up to rounding. Random draws are the exception across languages: each language has its own generator, so resampled results agree in distribution, not draw for draw.

## How it is built

12. **Python first, then Rust, then every language.** A method is first written in plain Python to be correct: easy to read and easy to check against its sources, with little thought for speed. Then the Rust core gets an optimal implementation with the same results and the same checks, and the core serves every language, Python included. The Python version stays as the reference.

13. **The reference and the core agree.** The Python reference and the Rust core give the same results up to rounding, and the tests check it. The core keeps the reference's order of operations wherever overflow or cancellation could change the result; any speed-up is welcome as long as that agreement holds. Each check has one definition and one error: the reference and the core apply it the same way, every language reports it the same way, and the tests check that they agree. This costs two implementations of every method; correctness is worth it.

14. **Contracts first.** Property tests come before the code, rather than tests on a few hand-picked examples, and they hold for every solver.

15. **Small footprint.** Few dependencies in every language: add one only when writing it ourselves would hurt correctness or clarity. Nothing whose runtime or setup cost outweighs the gain on Evalica's typically small inputs, or that does not build for every platform the core serves.

16. **Comments cite, never narrate.** Every formula and non-trivial computation carries an inline comment with its reference: the paper, equation or reference implementation it follows. Comments exist only for that, and for what the code cannot say, such as a safety invariant; explanations go in the docs.

## How it is documented

17. **Every public name has a docstring.** Functions, classes, fields, constants and modules, in every language and in the internal modules too. What explains a name goes in its docstring, not in a comment next to it.

18. **Real work on real data.** Every feature is shown solving a real task on a public dataset that anyone can download, pinned to a version, with its source and licence. Toy data is only for showing what a function takes and returns.

19. **Reproduce first, then add.** A case study first reproduces a published number, then shows what Evalica adds to it. When the numbers differ, the docs say by how much and why.

20. **Honest and short.** Say what a method assumes, where it breaks and what Evalica does not do. Every claim is either cited or computed when the docs are built. Plain words, short sentences, runnable code; no marketing. We do not make the user think.

21. **Every language tells the same story.** An example appears in every language that has the feature, side by side, with the same data and the same answer. Where a language lacks a feature, the docs say so plainly instead of leaving it out silently.
