# Implementation workflow

- The primary agent owns implementation, integration, testing, and benchmark execution. Handle routine integration directly.
- For each new feature or algorithm, implement it first, then request two independent code reviews. Use GPT-6.2 Sol at extra high (`xhigh`) for repository conventions and coding style. Use GPT-6.2 Astra at medium (`medium`) for correctness.
- Ask one GPT-6.2 Astra advisor at high (`high`) if implementation is stuck. Give the advisor the specific algorithm or design problem.
- Reviewers and advisors inspect algorithm code and give feedback. The primary agent runs and diagnoses all tests. Fix test scripts when the harness is at fault, and fix the implementation when the algorithm is at fault. Ask for follow-up review when the fix changes the reviewed algorithm.
- Keep routine integration and simple edits with the primary agent. Report benchmark metrics with their counting units and compare runtime only under comparable conditions.
