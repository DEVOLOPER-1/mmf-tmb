# MEETING SUMMARY

**Meeting:** Project Meeting: Gene-Feature Reduction and Selection Strategy, Experiment Planning, and Dataset Focus

**Date:** 12 October 2026

**Participants:**
- Dr. Mayada Hadhoud, Associate Professor, CSAI School, Zewail City
- Youssef Mohamed
- Mohamed Mourad

**Absent:**
- Eng. Rana AbdEl-Fattah Saleh, Teaching/Research Assistant at Zewail City and Bioinformatics Lead at VAMS Biome. She is responsible for the biological aspects of the project.

**Purpose of the Meeting:** To agree on the methodological direction for handling very high-dimensional gene-expression data (roughly 50,000 features against a few hundred samples). The meeting also covered how to position the work's contribution, what to search for in the literature, how to structure the first experiments, and which dataset to focus on first.

---

## 1. Executive Summary

The meeting centred on how to reduce or select gene features in a way that is both effective and explainable. The group discussed the limits of applying plain PCA, or any one-off method, to a feature space of about 50,000 genes. It considered alternatives that preserve a path back to biologically meaningful gene families, including family-wise PCA or clustering and an autoencoder-based gene embedding.

Key outcomes:

- The work should **compare several feature selection and reduction approaches and explain the results**, rather than trying one method and declaring it the best. Reporting such a comparison was described as a contribution in itself, given how sparsely this area is documented.
- The **downstream models stay simple and fixed** (basic regressors such as linear regression, SVM, decision tree and random forest). The **innovation is placed in the feature selection/reduction layer**, using Lasso as the starting baseline.
- The prediction task is **continuous regression, not classification**.
- Work proceeds on **two parallel tracks**: a literature search (including whether encoder-decoder gene embeddings have been used) and the first experiments.
- The group will **focus on one dataset first**. Two portal-based datasets were identified as candidates.
- The group wants **Rana involved in all future meetings** because of her expertise in the biological and bioinformatics aspects.
- A **follow-up meeting next week** was tentatively discussed, around 12:00–12:30, depending on Dr. Hadhoud's schedule.

Owners and deadlines for most actions were not stated in the transcript. See Section 4 and Section 9.

---

## 2. Key Discussion Points

### 2.1 Limits of PCA and the Family-Wise Reduction Idea

**Context:** The group discussed applying PCA to a gene feature space of about 50,000 genes. It raised the concern that dimensionality reduction loses the identity of the original features.

**Main points:**
- A single PCA over all ~50,000 genes was not the intended approach. The idea discussed was to divide the genes into about **1,000 families** and run PCA **separately per family** (about 1,000 times). Each run yields a new feature, and the resulting features are stacked into a feature list.
- This allows a **rollback to the gene family** behind any feature found to be important. The family has a known role or function, so the result can be explained biologically.
- A previously obtained result of about **82–83%** was mentioned in this context. The method it refers to and the metric are not clear in the transcript (see Section 9).
- A concern raised was that dimensionality reduction normally loses the nature of the original features. The family-wise approach was seen as an exception, because a feature can be traced back to its family.
- One participant said they had been against PCA but considered this variant viable. It was noted that PCA could be replaced by any other dimensionality-reduction technique.

**Conclusion:** The approach is considered possible and worth exploring further, with PCA treated as one option among several. It was not adopted as the sole method.

### 2.2 Why Compare Multiple Methods and Prioritise Explainability

**Main points:**
- Participants stressed the need to justify, from more than one angle, why a given selection or reduction approach is or is not suitable.
- The work should avoid the pattern of trying a single method, obtaining a result and declaring it best. Different approaches and feature sets should be tried and the results explained.
- The main contribution of the work was described as the **comparison of different selection techniques** and the **explanatory value** they provide, not any single technique.
- Reduction should be **guided** (for example by gene families) rather than unguided.
- Simply **reporting** what was tried, together with the explanation, was described as a contribution, particularly if no one has published such a comparison. This applies to the feature selection part specifically.
- This area is sparsely documented. Even recently published papers reportedly do not give details of the models or techniques used.

### 2.3 Autoencoder / Encoder-Decoder Gene Embedding

**Context:** An autoencoder-based approach was raised as an alternative to PCA.

**Main points:**
- The idea is to train an encoder-decoder architecture to encode gene data and reconstruct it. The trained **encoder is then used as an embedder** for feature engineering.
- Explainability or attention-based techniques could then be applied on top of the embedding. The transcripts are unclear on the exact technique (see Section 9).
- The idea was described as a good one that could also be used for experimental design. A participant said they would write it down and use it in designing the experiment.
- A participant said that searching for *encoder-decoder architecture for gene embedding* is the literature search they would carry out.
- If prior work is found, its architecture could be reused as a tool. If nothing exists, that would indicate novelty. Which of the two applies is to be determined by the literature search.

### 2.4 Dimensionality of the Gene Space

- It was pointed out that the number of genes in the data is **more than 74,000, not 50,000**.
- One suggestion was to apply the family-based reduction and select a **gene family related to the digestive system**. This matches the colon-related focus of the project's datasets. The wording in the transcripts is unclear on this point (see Section 9).

### 2.5 Task Definition: Continuous Regression

- The target biomarker is **continuous**, so the task is **regression, not classification**.
- The group will check the literature for whether anyone has already addressed this task. The group noted that it is not a problem if someone has. Results will be reported either way, and trial designs will follow.
- The search for encoder-decoder architectures for gene compression/embedding runs in parallel with this.
- Later in the meeting, participants confirmed the working task as **"reduction"** (feature reduction/selection).

### 2.6 Data Size and Model Choice

**Main points:**
- The core problem is a very large feature count (about 50,000) with only a few hundred samples (about 300–800). Participants said that, in practice, any classifier or regressor would face this same problem regardless of the model chosen.
- The problem to be solved is therefore **feature engineering**, with **basic models** as the downstream predictors.
- The set of basic regressors may include **linear regression**, which was noted to suit gene-expression data (where values reflect the activity or count of each gene), and a **small neural network**. Other candidates named were **SVM, decision tree, random forest** and similar models.
- The plan is to try the whole set of basic regressors, then test and report.

### 2.7 Experimental Pipeline and Innovation Scope

**Main points:**
- The regressors are to be held fixed. Innovation will be placed in the **feature selection/reduction layer** first.
- **Lasso** is the starting baseline. One participant noted that the work began with Lasso and that its output could be examined.
- Afterwards, the group will try more refined approaches, such as clustering-based reduction (a PCA-style method applied by cluster/family) and approaches that consider gene similarity.
- A key open issue is **traceability**: how to map the reduced features back to genes so the results can be explained. One approach mentioned was to apply a reduction first, then feature selection, and examine the result after training. The transcripts do not make this fully clear (see Section 9).
- Participants stated that the work will **not innovate in the AI/regression model** itself. It will innovate in **feature selection**, and any new component must be checked against the literature to make sure it is not the same as existing work.
- The innovation was described as a **combination of literature review and the level of experimentation**.
- Participants noted that comparable earlier projects had smaller sample counts than ~800, in the range of a few hundred (the exact figures are unclear), and still proceeded. A small dataset in the DepMap portal (about 50 cases) was also mentioned (see Section 9).
- One participant said the pipeline looked good and the group would "play with" it, starting at the feature selection layer.

### 2.8 Work Organisation: Two Tracks

- The group agreed to work on **two things in parallel**: one track on the **literature** and one on the **experiments**.
- On the experimental side, the options are feature selection methods (1, 2, 3, 4…) or feature reduction methods, and ways of **grouping features** in a guided manner.
- Participants were encouraged to start preliminary experiments right away and observe what happens.
- At one point a participant said they were being asked to do the work. The remark was lighthearted and the discussion went on; no objection is recorded.
- The transcripts do not state who takes which track (see Section 4).

### 2.9 Dataset Selection

**Main points:**
- The group should **focus on one dataset first**.
- A question was asked about which publications use the candidate datasets and which are the most popular. The answer was "a lot", and not all of them are classification studies.
- A dataset is favoured when its results can **easily be compared with the literature** ("who did what").
- Two candidate datasets were identified, **TCGA and CPTAC** (the English transcript renders the second as "CBTS"). Both are accessed through the same portal (GDC) and share the same analysis approach. Participants gave approximate sample counts of about 800, 600, 554 and 201, but the transcripts do not make clear which count belongs to which dataset (see Section 9).
- The data was described as **balanced between normal and tumour tissue** (about 798 versus 796 or 786). Participants noted that this balance means the work is not a classification task and that classification-style evaluation is not the focus (the wording is ambiguous).
- Some portal filters were described as unusual and of limited use. The "start" area of the portal was identified as the point of interest.

### 2.10 Involvement of Rana

- Participants stated that Rana is the strongest on the bioinformatics/biological side of the work and could guide the team.
- It was said that **she should be with the team in all meetings**, and a question put to the group was attributed to her interest in the topic.

### 2.11 Follow-Up Meeting

- A follow-up meeting is needed.
- Dr. Hadhoud has no meeting next week, but might have one around **12:00 or 12:30** with the director. If she is free at 12:00, the follow-up meeting would take place then.

---

## 3. Decisions and Agreements

| # | Decision / Agreement | Context | Conditions / Notes |
|---|---|---|---|
| 1 | The work will compare **multiple feature selection/reduction methods** and explain the results, rather than rely on a single method. | The main contribution is the comparison and its explanatory value. | PCA is one option among several. |
| 2 | **Downstream models stay fixed and simple** (basic regressors). Innovation is placed in the **feature selection/reduction layer**. | The data has ~50,000 features and only a few hundred samples. | Lasso is the starting baseline. |
| 3 | The task is **continuous regression, not classification**. | The target biomarker is continuous. | The biomarker is not named in the transcripts (see Section 9). |
| 4 | Work proceeds on **two parallel tracks**: literature and experiments. | Novelty must be checked against published work. | Owners for each track are not specified. |
| 5 | The group will **focus on one dataset first**. | This keeps the work comparable to the literature. | Which dataset was not finalised. |
| 6 | **Rana should be included in all future meetings.** | Her expertise in the biological/bioinformatics side was cited. | Mechanism and owner not specified. |
| 7 | **A follow-up meeting** will be held. | Needed for the next stage. | Next week, around 12:00–12:30, subject to Dr. Hadhoud's availability. |

The following were raised as **suggestions or proposals** and were not confirmed as decisions:
- Family-wise PCA or clustering of genes, with rollback to the gene family.
- An autoencoder/encoder-decoder gene embedding.
- Selecting a digestive-system-related gene family.
- Applying a reduction followed by feature selection.

---

## 4. Action Items

| # | Action | Owner | Deadline | Dependencies / Notes | Expected output |
|---|---|---|---|---|---|
| 1 | Conduct a **literature review** on feature selection and reduction for gene-expression data in this task, and verify that any intended contribution is not already published. | Not specified (track assignment not recorded) | Not specified | Informs experiment design. | Literature findings and a novelty check |
| 2 | Search specifically for **encoder-decoder / autoencoder architectures for gene embedding or compression**. | A participant stated "this is the search I'm going to do". The speaker is not identifiable from the transcripts. | Not specified | Determines whether an existing architecture can be reused. | Findings on existing architectures or an absence of prior work |
| 3 | Check whether **continuous (regression) prediction of the biomarker** has been published, and report the outcome. | Not specified | Not specified | Not a blocker if prior work exists. | Report of findings |
| 4 | Begin **baseline experiments** with a fixed set of basic regressors (linear regression, small neural network, SVM, decision tree, random forest and others), using Lasso as the initial feature selection baseline. Then test and report. | Not specified (experiments track) | Not specified; participants were encouraged to start right away. | Dataset choice (item 6). | Baseline results and report |
| 5 | **Design the experiments/trials**: candidate feature selection/reduction methods, guided grouping of features, and the autoencoder idea. | Not specified | Not specified | Depends on the literature findings (items 1–3). | Experiment design |
| 6 | **Select the first dataset** for focused work and identify the most-used publications for it. | Not specified | Not specified | TCGA and CPTAC discussed as candidates. | Selected dataset and a list of key publications |
| 7 | **Include Rana in all future meetings** and seek her guidance on the biological aspects. | Not specified | Not specified | Her availability. | Rana's participation |
| 8 | **Schedule and confirm the follow-up meeting.** | Not specified | Next week, around 12:00–12:30, tentative. | Dr. Hadhoud's availability. | Confirmed meeting time |

---

## 5. Open Items / Pending Questions

1. Who is responsible for the literature track and who for the experiments track?
2. Which dataset will be used first: TCGA, CPTAC, or another?
3. How will reduced features be **traced back to genes** and explained biologically?
4. Does prior work exist on encoder-decoder gene embeddings, and does prior work exist on continuous regression for this biomarker? Both are to be answered by the literature search.
5. How will gene families be defined for the family-wise approach (source and number of families, with about 1,000 mentioned)?
6. Is the correct gene count about 50,000 or more than 74,000?
7. Is the follow-up meeting confirmed for next week at 12:00 or 12:30?
8. What reporting format and deadline apply to the planned results?

---

## 6. Risks, Concerns, and Considerations

- **High dimensionality with few samples.** About 50,000 features against a few hundred samples means any model will face the same difficulty. This is why feature engineering is the focus.
- **Loss of feature identity.** Standard dimensionality reduction loses the nature of the original features, which weakens explainability. Mitigation: group-wise reduction with rollback to gene families.
- **Single-method risk.** Choosing one method without comparison undermines the value of the work. Mitigation: try multiple approaches and explain them.
- **Novelty risk.** Any proposed innovation (for example an autoencoder embedding) may already exist, so it must be verified against the literature.
- **Scarce documentation in the literature.** Existing papers often give few methodological details, which makes comparison and justification harder.
- **Limited biological expertise in the room.** Rana, who leads the biological aspects, was absent, and participants stressed that her guidance is needed.
- **Small comparable datasets.** Participants noted that comparable earlier projects had only a few hundred cases.

---

## 7. Next Steps

1. Run the **literature review** and the **encoder-decoder embedding search**, and check prior work on continuous prediction of the biomarker.
2. Choose the **first dataset** and review its key publications.
3. Start **baseline experiments** with the fixed set of basic regressors and Lasso as the feature selection baseline.
4. **Design experiments** for the alternative reduction/selection approaches, guided by the literature findings.
5. **Involve Rana** in the next meeting for biological guidance.
6. **Hold the follow-up meeting** next week (tentatively 12:00–12:30), subject to Dr. Hadhoud's availability.

---

## 8. Detailed Discussion Record

### 8.1 Rationale for Family-Wise Reduction

The discussion began with the problem of applying PCA to gene data. The proposed alternative was to avoid one PCA over all genes. Instead, genes would be organised into about 1,000 families, with PCA run once per family. Each run adds a new feature to a growing stack. Because every feature comes from a family, a top-ranked feature can be traced back to the family that produced it. That family has a known role, so the result becomes explainable.

A participant referred to an earlier result of about 82–83% in connection with this reasoning. She said that a method with such a score might look better, but that if it selected unknown genes there would be no way to explain them. In contrast, working from known gene families, with clustering within each family, preserves interpretability.

### 8.2 Contribution and Methodological Rigour

The group agreed that the contribution lies in comparing selection techniques and explaining the differences. Participants were encouraged to avoid single-method conclusions and to test several methods and feature sets. PCA was framed as one choice whose output must be interpreted. Reporting the comparison was described as a contribution given how little published detail exists on this part of the work, including in recent papers.

### 8.3 Autoencoder Idea

The autoencoder concept was introduced during the discussion of alternatives. The encoder would learn to encode and reconstruct gene data and would then serve as the embedder for downstream models. The group considered it useful for feature engineering and experimental design. A literature search is to establish whether such an approach has been used for gene embedding. If prior work exists, its architecture could be adopted as a tool. If none exists, this would support novelty.

### 8.4 Experimental Design and Modelling Scope

The problem was restated as feature engineering plus basic regression. The regressors are to be fixed and run as a standard set. Lasso is the starting point, and further innovation will be introduced at the feature selection layer. The group emphasised that modelling itself will not be the innovation and that any new element must be checked against existing work. The reduction would be guided, for example by clustering or similarity of genes, and the group acknowledged that mapping back to genes needs more thought.

### 8.5 Dataset and Task Framing

Later in the meeting the discussion turned to datasets. The group agreed to start with one dataset and favoured one that allows easy comparison with published work. TCGA and CPTAC were named, both through the same portal. Participants noted that the data is balanced between normal and tumour samples and confirmed that the work is on **reduction** rather than classification. Rana's role was highlighted as important for guidance on the biological and bioinformatics aspects.

---

## 9. Items Requiring Confirmation

1. **Source quality.** The transcripts have no speaker labels, and both the English and Arabic versions contain many recognition errors. The Arabic version in several places differs from, or garbles, the English. Attribution of statements to individuals was therefore avoided, except where the transcript names the person (a remark addressed to Mohamed Mourad and the mention of Rana).
2. **Dr. Ahmed Abdelsamea.** The instructions referred to Dr. Ahmed Abdelsamea, who does not appear in the transcripts and is not listed as a participant. Please confirm whether he should be included.
3. **Meeting date.** The date given (12 October 2026) differs from the transcript file timestamps (18 October 2026). The 12 October date is used here.
4. **Segment order.** The final transcript segments carry timestamps in descending order (about 1409s down to 862s). They are treated here as the closing part of the meeting, in the order shown.
5. **"Ascendol" and the 82–83% figure.** The method name is unclear, and the metric and dataset for the score are not stated.
6. **Biomarker.** The transcripts say only "biomarker" and "continuous". Project context suggests tumour mutational burden (TMB), but this is not stated in the transcript.
7. **Gene count.** 50,000 versus more than 74,000 genes.
8. **Digestive-system family.** The English and Arabic wording differs, and the reference to "digestive system" appears only in the Arabic version. The exact meaning and whether it was a proposal should be confirmed.
9. **Autoencoder explainability technique.** The transcripts refer to "attention" or "players' modes" and give no clear method.
10. **Dataset sample counts.** Figures mentioned (about 800, 600, 554, 201, and 798 versus 796 or 786) cannot be matched to specific datasets. For reference, the project spreadsheet lists GDC Portal colon at 786 cases and TCGA at 400+. The second dataset is rendered as "CBTS" in English and is presumed to be CPTAC.
11. **Prior-project sample sizes.** Figures such as 800, 700, 600, 400, 300 and 200 are inconsistent across the two versions.
12. **DepMap.** The mention of a small dataset of about 50 cases appears inconsistent with the 1,700+ total listed in the project spreadsheet.
13. **"Second experiment."** Participants referred to a second round or second experiment without defining it.
14. **Reduction followed by feature selection.** The final point in the traceability discussion is unclear, including the method referred to in the English version as "an F".
15. **Closing remark.** The final line of the Arabic version may refer to a schedule or registration. The meaning is unclear.
16. **Follow-up meeting.** The reference to a meeting with "the director" and the "Magisterium" is unclear in the English version and absent from the Arabic one. Please confirm the time.
17. **Lighthearted remark.** The "you're telling me to do the work" exchange is recorded only as context. Please confirm that no concern about workload was intended.

---

## 10. Final Action-Oriented Recap

**Decided:**
- Compare multiple feature selection/reduction methods and explain the results.
- Keep downstream regressors simple and fixed, and innovate at the feature selection/reduction layer, starting from Lasso.
- Treat the task as continuous regression, not classification.
- Run literature and experiments in parallel.
- Focus on one dataset first.
- Involve Rana in all future meetings.

**To be done:**
- Literature review and novelty check, including encoder-decoder gene embedding.
- Check prior work on continuous prediction of the biomarker.
- Select the first dataset (TCGA or CPTAC).
- Run baseline experiments and design alternative approaches.
- Schedule the follow-up meeting.

**Who:** Owners were not specified for any action, with the exception that one participant volunteered the encoder-decoder gene embedding search (identity not clear in the transcript).

**By when:** The only timeframe mentioned was the follow-up meeting next week (tentatively 12:00–12:30). No deadlines were set for other actions.

**Unresolved:**
- Assignment of tracks and owners.
- Choice of dataset.
- Method for tracing reduced features back to genes.
- Gene count and dataset sample sizes.
- Whether prior work exists on the proposed approaches.
- Confirmation of the follow-up meeting time.
