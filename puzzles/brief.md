# Ten atmospheric physics puzzles

Work only in {folder}. You have 600 seconds from T3 start through your
final response. Use one CPU worker. Use the project interpreter and installed
libraries including {peers}. Choose any installed scientific package or
implement the physics yourself. No other attempts, shared skills, repository
source, runner inspection, internet, installation, or delegation.

Read case.json. Each ID has a question, inputs and three groups of requested
scalar names. Use coherent SI units throughout. Write solution.py defining
solve(key, inputs) for each two-digit key. Return a flat dictionary of finite
numbers for all named outputs, with no nested groups. Only use supplied
inputs. No external files. Handle fresh values within 60 seconds per packet.
Use this monitored command for probes and the final run. It writes results.json.

    cd {folder}
    dev-run light -- {python} -I {runner} solution.py

Write report.json keyed by problem ID. Each value is a concise explanation
string addressing these four criteria. Exclude software and author names.

{criteria}

Scoring per puzzle out of ten

* Anchor 1.5, inference 2.5 and forecast 3.5. Fields have equal weight in
  a group. Half is measured on original data, half on unseen inputs.
  Credit requires agreement with a clean original replay. Reference
  tolerance is 1e-4 relative or 1e-30 absolute.
* Complete repeatable outputs on both packets earn 0.5 if any science
  credit was earned.
* Each written criterion earns up to 0.5 from two independent judges.
  Balance, rival and sensitivity require the entire anchor, inference and
  forecast group respectively to be correct on original inputs. The check
  requires a correct original field. Wrong inputs propagated consistently
  cannot justify an incorrect scientific claim. Specific evidence is required.
* Timeouts score zero. There is no bonus for speed or software choice.
