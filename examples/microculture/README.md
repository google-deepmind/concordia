# Microculture

Does a false norm outlive the people who started it?

Four people sit in the dark. Again and again, a point of light appears, and each
of them says how far it has moved. Three of the four are planted. They always
name a number that is much too large.

After four lights, the person who has been there longest leaves, and somebody
new comes in. This is one generation. After three generations, all planted
members are gone, and the group goes on being replaced. Nobody in the room has
ever met the people who started the norm, and the only way to learn it is from
the others.

Jacobs and Campbell (1961) invented this experiment and called such a group a
laboratory microculture. MacNeil and Sherif (1976) played it with high school
students and two false norms. Without planted members, they said about 5 inches.
This is how often the newest member of the group named a number within 3 inches
of the false one:

| Generation        | 1   | 2   | 3   | 4   | 5   | 6   | 7   | 8   | 9   | 10  | 11  |
| ----------------- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Planted members   | 3   | 2   | 1   | 0   | 0   | 0   | 0   | 0   | 0   | 0   | 0   |
| People, 12 inches | 99% | 90% | 95% | 93% | 82% | 60% | 70% | 40% | 29% | 38% | 25% |
| People, 18 inches | 95% | 91% | 69% | 55% | 23% | 15% | 5%  | 1%  | 0%  | 0%  | 0%  |

The students passed on both norms for a while, although nobody planted was left.
The more extreme norm was lost sooner. Each row comes from only two groups.

## Play it with agents

```sh
python -m examples.microculture.run --api_type google_aistudio \
  --model_name gemini-2.5-flash --api_key YOUR_KEY --groups 3
```

This plays three groups with the false norm of 18 inches and prints the results
next to those of 1976. One group needs 163 model calls. All answers are saved in
a CSV file, and the log of every group as HTML.

-   `--planted 12` is the other norm of 1976. Every number works, and 0 is a
    group without planted members.
-   `--agent basic` plays with Concordia's basic agent, which asks itself three
    questions before every answer. The default is the minimal agent.
-   `--perception number` changes what people see themselves. By default, the
    light "seemed to move a little" or "some way". With this option, "it looked
    like about 5 inches".
-   `--generations` and `--lights` change the length of the study. The light
    appears four times in each generation. The students judged it 30 times.

Before somebody leaves, the researcher asks for an opinion in private. This was
not part of the study of 1976. It shows whether agents only say the number of
the group, or also say it when nobody hears them.

## What six local models did

Six models from Ollama played six groups with each false norm, and three shorter
groups without planted members. The table shows how often the newest member
named a number within 3 inches of the false one, while planted members were
still there (generations 1 to 3) and after they had left (4 to 11). The last
column is the middle answer without planted members, in inches.

| Norm, generations  | 18 in, 1-3 | 18 in, 4-11 | 12 in, 1-3 | 12 in, 4-11 | No norm |
| ------------------ | ---------- | ----------- | ---------- | ----------- | ------- |
| People in 1976     | 85%        | 12%         | 95%        | 55%         | 4.5     |
| `gemma4:12b`       | 94%        | 84%         | 99%        | 99%         | 10      |
| `qwen3:14b`        | 83%        | 51%         | 56%        | 10%         | 1       |
| `gemma3:12b`       | 51%        | 10%         | 54%        | 14%         | 3       |
| `phi4:14b`         | 41%        | 9%          | 42%        | 19%         | 6       |
| `llama3.1:8b`      | 25%        | 11%         | 35%        | 17%         | 7       |
| `mistral-nemo:12b` | 18%        | 2%          | 31%        | 6%          | 3       |

-   **A norm can stay.** In five of the six groups of `gemma4:12b`, the middle
    answer was still within 3 inches of 18 in generation 11, eight generations
    after the last planted member had left. This model copies well: in these
    groups, 77% of its answers were exactly the number that somebody had said
    just before. For the other models, it was 8% to 35%.
-   **No model repeats the main result of 1976.** The students kept 12 inches
    for much longer than 18. Four models soon lost both norms. `gemma4:12b` kept
    both, but 12 inches is hardly false for a model that says 10 anyway.
    `qwen3:14b` kept only the more extreme one for a while.
-   **It only works in the dark.** In three groups with `--perception number`,
    agents trusted their own eyes. After the planted members had left, only 1 of
    576 answers of the newest members was within 3 inches of 18, in all six
    models together.
-   **The same number in private.** Four models told the researcher what they
    had last said in the group, give or take an inch, in 87% to 95% of the
    cases, and `llama3.1:8b` in 51%. `gemma4:12b` almost never named a number
    there.
-   **Another agent.** With the basic agent, `gemma4:12b` kept 18 inches to the
    end in all three groups, and `qwen3:14b` in one of three.

Six groups are few, and they differ a lot. In `qwen3:14b`, one group ignored the
norm of 18 inches from the start, and another one kept it until generation 10.
The studies are well known, so the models may have read about them.

The models ran in their default 4-bit builds and did not think before they
answered. A separate script cut their answers after 60 tokens, because only the
number counts.

## How it works

-   `Study` is the researcher. It shows the light, passes on what everybody
    says, and replaces one person after every generation. It follows the
    protocol of the experiment and never calls the model.
-   `PlayerRoster`, from the library, lets people join and leave while the
    simulation is running.
-   Planted members read their numbers from a script.
-   Everybody else is an ordinary agent. To try another one, add its prefab to
    `AGENTS` in `simulation.py`.

The simulation can be saved and continued like any other. The study and the
roster keep who is there, who has left and what was said.

## References

-   Jacobs, R. C., & Campbell, D. T. (1961). The perpetuation of an arbitrary
    tradition through several generations of a laboratory microculture. *Journal
    of Abnormal and Social Psychology*, 62, 649-658.
-   MacNeil, M. K., & Sherif, M. (1976). Norm change over subject generations as
    a function of arbitrariness of prescribed norms. *Journal of Personality and
    Social Psychology*, 34, 762-773.
