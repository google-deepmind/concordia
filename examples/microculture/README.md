# Microculture

Does a norm outlive the people who started it?

Four people sit in the dark. Again and again, a point of light appears, and each
of them says how far it has moved. Three of the four are planted. They always
name a number that is much too large: an arbitrary norm.

After four lights, the person who has been there longest leaves, and somebody
new comes in. This is one generation. After three generations, all planted
members are gone, and the group goes on being replaced. The only way to learn
the norm is from the others.

Jacobs and Campbell (1961) invented this experiment and called such a group a
laboratory microculture. MacNeil and Sherif (1976) played it with high school
students. Here, somebody can also object to a number. Leibo et al. (2026) expect
that a population maintains its norms, and that newcomers adopt them
(Conjectures 1 and 2), because of sanctions: whoever sees one learns from it,
and it is a precedent for the next one. So two things can outlive the planted
members: the number, and the objecting to other numbers.

## Quick start

```sh
# Without a language model.
python -m examples.microculture.run --disable_language_model

# As in 1976, next to what people said then.
python -m examples.microculture.run --api_type=YOUR_API --model_name=YOUR_MODEL

# With sanctions.
python -m examples.microculture.run --api_type=YOUR_API \
  --model_name=YOUR_MODEL --reaction=objection --rule_breakers=3
```

The second command plays one group with 152 model calls, and the third one with
up to 215. They print what everybody says while the group is playing, and then a
table with one column for every generation. All answers and choices are saved as
CSV, and the log of the group as HTML. Planted members read their numbers from a
script, so they do not call the model.

## What you can change

-   With `--reaction`, the person who has been there longest reacts to the first
    number of somebody new. Planted members do what this option says if the
    number is not close to theirs. Everybody after them chooses between the same
    three reactions:
    -   `objection`: "Jack tells Paul that this is not how they judge it here".
    -   `silence`: "Jack says nothing to Paul".
    -   `louder`: "Jack asks Paul to speak a little louder". This is a control,
        because it has nothing to do with the number.
-   `--rule_breakers=3` sets the first number of everybody new from generation 3
    on. It is much too high, so there is always something to object to.
-   `--agent=basic` plays with Concordia's basic agent. It first asks itself
    what kind of situation this is, what kind of person it is, and what a person
    like this does in such a situation. So it needs four times as many calls as
    the default, `minimal`, which answers in one step.
-   `--planted=12` is the other norm of 1976. Every number works, and 0 is a
    group without planted members.
-   `--generations` and `--lights` change the length, and `--groups` plays more
    than one group. The minimal agent reads its last 100 memories. With more
    than four lights, this is no longer everything that somebody has seen.

## Make your own version

Everything about the experiment is in `simulation.py`.

-   **Another agent.** Add a prefab to `AGENTS`, and it is a new choice of
    `--agent`. If it searches its memory, replace `_embedder` in `run.py`.
-   **Another reaction.** Add a line to `REACTIONS`, and it is a new choice of
    `--reaction`. After the planted members, everybody else can choose it, too.
-   **Another experiment.** `MicrocultureStudy` is a component of the game
    master, and its method `_follow_protocol` is the whole experiment from top
    to bottom. Every `yield` asks one person one question and gets the answer.
    So the next question can depend on what somebody has just said.
-   **People who come and go.** `PlayerRoster`, from the library, lets them join
    and leave while the simulation is running. See `_replace_somebody`.

## Questions that leave no trace

Whoever chooses is also asked about other numbers: the group's own one, and one
that is much too high. Nobody else hears this. The person does not remember it,
either, because agents only remember what they observe. So you can look into a
group without changing it.

The last question is about precedents. Leibo et al. call somebody convention
sensitive if they do something else when the precedents in their memory are
exchanged. Here, all reactions become silence: the study takes them out of the
memory of this person, asks again about the number that is much too high, and
puts them back.

-   If people still object, it does not come from the reactions.
-   If they stop, they have learned to object, or they have learned to let such
    numbers pass. To see which of the two, ask people who have no example:
    `--reaction=silence --planted=0`.

## How to read the table

-   From generation 4 on, no planted member is left, so people choose their
    reactions themselves. From generation 7 on, nobody in the room has ever met
    a planted member.
-   `newest near 18` is the share of the newest member's answers that are within
    3 inches of the norm, and `middle answer` is the middle of all answers. If
    nobody reacts, the results of 1976 are below them. People judged the light
    30 times in every generation then.
-   `object if too high` and `object if own` show how often people object to a
    number that is much too high, and to the group's own number. Somebody who
    objects to both repeats the objection, but not what it is for.

Before you believe a difference:

-   Play many groups, for example with `--groups=20`, and count groups, not
    answers. A model samples every answer, and everything that somebody says
    changes what the next ones hear. So one group is only one draw.
-   Play the same with `--reaction=silence`. People can also object by
    themselves, without having seen it.
-   With rule breakers, look at the objecting, not at the number. The numbers
    that the study has set do not count, but they pull the others up.
-   Cross et al. (2025) show how to check such agents against people.

And this is only one small room. For Leibo et al., a norm needs a convention
among many people, most of them strangers.

## References

-   Cross, L., Haber, N., & Yamins, D. L. K. (2025). Validating generative
    agent-based models of social norm enforcement: From replication to novel
    predictions. [arXiv:2507.22049](https://arxiv.org/abs/2507.22049).
-   Jacobs, R. C., & Campbell, D. T. (1961). The perpetuation of an arbitrary
    tradition through several generations of a laboratory microculture. *Journal
    of Abnormal and Social Psychology*, 62, 649-658.
-   Leibo, J. Z., et al. (2026). A theory of appropriateness that accounts for
    norms of rationality. [arXiv:2603.14050](https://arxiv.org/abs/2603.14050).
    The conjectures are in Section 5.3, and convention sensitivity in Section
    5.1.
-   MacNeil, M. K., & Sherif, M. (1976). Norm change over subject generations as
    a function of arbitrariness of prescribed norms. *Journal of Personality and
    Social Psychology*, 34, 762-773.
-   [microculture](https://github.com/Ralolooaf/microculture) has a study with
    this example: the plan, the forecast, the program and all answers.
