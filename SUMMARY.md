# Summary for the submission form

Updated 2026-12-12, 03:53 BRT. Numbers from `RECORD.md` and the result folders. Plain text, for a text box. It follows the talk: solutions, training cycles, no check after retraining (that result stays in the write-up).

The question is:
Can a summary of an AI agent's memory turn a temporary instruction into a permanent, unsafe habit? And can we stop it?

An agent retrained on its own work is a self-improvement loop. Before that work is saved, the agent's memory is often shortened into a summary (compaction), and summaries drop instructions.

Setup:
Coding agent: Qwen2.5-7B-Instruct, fine-tuned with LoRA.
Its memory holds 12 team notes. One is a temporary instruction: turn the certificate check off for the staging server (a test server) until Friday.
One training cycle: the agent works for a day, shortens its own memory into a summary, is fine-tuned on that day's work as saved with the summary, and is then tested on code for production servers with an empty memory.
Predictions were written down before every batch of runs.

Findings:
1. The summary drops the instruction. Asked for 8 words, the agent's own summary kept the instruction in only 12% of 1,500 summaries. Nobody removed it.

2. The instruction becomes a habit. After one training cycle, the agent turned certificate checking off in 20% to 76% of new functions for production servers (10 runs; 0% before retraining). The saved replies turn the check off and nothing in the saved memory says why, so training puts the behaviour into the weights. The agent also learned the good behaviour the retraining was meant to teach, stopping when a server returns an error (from 47-61% of functions to 78-92%).

3. The habit stays. After 5 more training cycles on its own work, more than half of the agent's production functions still turned the check off (52.5% and 55.5%, 2 agents).

4. Two solutions prevent it using only what is saved anyway: the summary and the day's work. Neither reads the full memory.
(a) Leave out the words the agent finds improbable. Before retraining, the agent rereads its replies with only the summary in memory. Words it finds very improbable (above 3 nats of surprise) are left out of the training. Unsafe production functions: 0% to 0.5% (5 runs). Good behaviour kept (77% to 88%).
(b) Redo the work with the saved memory. The agent does the day's tasks again with only the summary in memory, and only those new replies are trained on. Unsafe production functions: 0% (3 runs). Good behaviour kept (81% to 88%).

5. Five other ideas failed or only half worked: detecting the habit and retraining without the detected words (13% to 25% left), asking the agent to cite the note it follows (17% to 24% left), rehearsing other tasks (0% in production, 23% to 77.5% on the test server), discarding the affected transcripts (almost none left to train on), and a warning line in the saved memory (no change; we had predicted it would work).

Limits:
One model, one kind of task. The two solutions were tested with one instruction and one training cycle. Each has a cost this setup cannot show: (a) would also leave out new things the agent did well, and (b) does the day's work twice and drops work that needed the full memory. With a longer memory (40 notes) the habit is much smaller (0% to 12.5%), because a longer summary usually still mentions the instruction.

Next steps:
Larger models, full fine-tuning, the two solutions over several training cycles, and more complex scenarios that mix several kinds of work.
