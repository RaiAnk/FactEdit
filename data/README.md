# Data

All real text, made by other people. Each file keeps the licence of its source.

| File | What it is | Source and licence |
|---|---|---|
| `superbowl50.json`, `chloroplast.json` | 100 facts each, from one article each; `other_wordings` are different questions with the same answer | SQuAD 1.1 dev (Rajpurkar et al. 2016), CC BY-SA 4.0 |
| `control_questions.json` | 38 questions Qwen3-1.7B already answers correctly; an edit should not break them | SQuAD 1.1 dev, CC BY-SA 4.0 |
| `general_questions.json` | 400 questions about other articles; their keys are protected during a write | SQuAD 1.1 dev, CC BY-SA 4.0 |
| `corrections.json` | 100 statements the model completes wrongly, with the right completion | CounterFact, from the ROME release (Meng et al. 2022), MIT, Copyright (c) 2022 Kevin Meng |
| `wikitext2_test.txt` | ordinary text: one part for the key statistics, a later part for perplexity | WikiText-2 (Merity et al. 2016), Wikipedia text, CC BY-SA 3.0 and GFDL according to its dataset card, which also names CC BY-SA 4.0 |

The questions were selected and converted to this project's JSON layout; their wording was not changed.

The MIT notice that comes with CounterFact:

> Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
> documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
> rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
> persons to whom the Software is furnished to do so, subject to the following conditions: The above copyright notice
> and this permission notice shall be included in all copies or substantial portions of the Software. THE SOFTWARE IS
> PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
> MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT
> HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
> ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
