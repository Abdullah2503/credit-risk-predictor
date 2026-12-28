# What changed, in plain language

This explains the same changes as [technical-details.md](technical-details.md), without assuming you know programming.

## What this project does

Imagine someone asks a bank for a loan. The bank wants to know how likely it is that this person will fall seriously behind on payments.

This project answers that. You give it facts about a person, such as age, income, debts and past late payments. It gives back:

- a **risk score**, for example 47%;
- a **decision**, APPROVE or REJECT. It rejects anyone at 8.6% or higher;
- the **main reasons** behind the score.

It learned to do this by studying 150,000 past borrowers.

## The short version

The "brain" that calculates the risk was good, and **it has not been changed**. The problems were around it: how it takes in information, how it explains itself, and how it gets put online. Five problems were fixed.

## Problem 1: It could not be put online from GitHub

**What was wrong.** Think of a flat-pack table whose box is missing the tabletop. The instructions for putting the project online said "now add the trained brain", but that file had been left out of GitHub. The setup would have stopped there.

**What changed**

- The two missing files are now included: the trained brain, and the small settings file with the 8.6% cut-off.
- The settings file used to contain folder names from the computer it was made on. Those were removed because GitHub is public.
- The project now lists the exact versions of the main tools used to train the brain. A saved brain may not open properly with different versions, a bit like a document made in one version of a program looking wrong in another.

## Problem 2: Leaving out income confused it about debt

**What was wrong.** Debt can be described in two ways:

- as a **share of income**: "half my income goes to debt", written as 0.5;
- as an **amount of money**: "I pay $2,000 a month".

If income was left out, the project assumed the debt number was in dollars. Someone who wrote 0.5, meaning "half my income", was treated as owing **50 cents a month**. A person with small debts and a person whose debts equalled their whole income got exactly the same score.

**What changed.** There is now a separate box for debt in dollars, called `monthly_debt`.

- If you know the income, give the debt as a share or in dollars, but not both.
- If you don't know the income, give the debt in dollars.

If the information doesn't make sense, the project explains what it needs instead of guessing.

## Problem 3: Too many late payments made someone look safer

**What was wrong.** In the original data, the numbers 96 and 98 in the late-payment boxes were not real counts. They were special codes, like writing "99" on a form to mean "other".

The project knew about the codes, but it also applied that rule to information typed in by users. For the same example person:

| Late payments typed in | Risk | Decision |
| --- | --- | --- |
| 95 | 65% | REJECT |
| 96 | 8% | APPROVE |

One more late payment turned a clear rejection into an approval.

**What changed.** The late-payment boxes now accept only 0 to 95. That leaves plenty of room, because the highest real count among all 150,000 people was 17.

## Problem 4: Some people were given an untrue reason

**What was wrong.** When the project rejects someone, it lists reasons. One of them was "Credit utilization combined with past delinquencies". In plain words: "you use a lot of your available credit **and** you have paid late before".

The project showed this even to people who had **never** paid late. About 1 in 4 rejected people in the test group had no late payments, and 95% of those were told that late payments had counted against them.

For those people, the number behind that reason only measured how much of their credit they were using. The calculation was fine, but the wording was wrong.

**What changed.** People with no late payments now see "Overall revolving credit utilization" instead. People who did pay late still see the original wording. Nobody's score changed.

## Problem 5: It accepted nonsense

**What was wrong**

- **Spelling mistakes were ignored.** If someone typed `monthlyIncome` instead of `monthly_income`, the project carried on as if no income had been given, without saying so.
- **"Infinity" was accepted** as a real number and given a score.
- **"Not a number" crashed the request** with an unhelpful error.

**What changed.** All three now get a clear message saying which box is wrong. These messages also no longer repeat the person's private details back.

## How it was checked

- There were 13 automatic checks. There are now **24**, and all of them pass. The 11 new ones cover these five problems, so if one comes back, a check should fail.
- The example in the README gives exactly the same answer as before: 47.2% risk, REJECT.
- The full online package (called a Docker image) was not built, because the tool for that was not installed on the computer used.

## What you need to do differently

- **When you don't know the income,** fill in `monthly_debt` in dollars instead of `debt_ratio`.
- **Use the exact field names.** Misspelled or extra fields are now refused.
- **If you train the brain again,** save the brain and its settings file to GitHub together, because the cut-off belongs to that brain.

## What was not changed

Some smaller things are still open:

- The checks do not yet run by themselves whenever the code changes on GitHub.
- When someone has paid late, several of the listed reasons can describe the same late payments.
- People with an income of exactly 0 are still handled imperfectly. Fixing that means training the brain again.
- Age is used in the score. Many countries have rules about using age in lending, so check them before using this for real decisions.
- The setup guide in the README skips the first installation step.

This is a strong learning and portfolio project. It should not make real loan decisions without expert and legal review.

## Small dictionary

| Word | Meaning |
| --- | --- |
| Model ("brain") | The part that learned from past borrowers and calculates the risk |
| Threshold ("cut-off") | The risk level where APPROVE becomes REJECT, here 8.6% |
| Credit utilization | How much of your available credit you are using |
| Delinquency | A late or missed payment |
| API | The doorway other programs use to send information in and get an answer back |
| Error 422 | "I understood your request, but something in it is not valid" |
| Error 500 | "Something broke on my side" |
| Docker | A way to pack a program with everything it needs so it runs the same anywhere |
| GitHub | The website where the project's code is stored |
| Branch | A separate copy of the code where changes are made before joining the main version |
