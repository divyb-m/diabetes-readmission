# Predicting 30-Day Hospital Readmission

Question: Which patients leaving the hospital come back within 30 days, and what a
hospital should do about it. I used a logistic regression model on 100,114 diabetic
inpatient encounters, validated on patients the model never saw during training.

At the chosen threshold the model flags about 52 patients per 1,000 discharges.
28.5% of those flagged are readmitted within 30 days, against a background rate
of 11.3%.

## Why this question?

US hospitals are penalized for excess 30-day readmissions under the Hospital
Readmissions Reduction Program. The penalty caps at 3% of base Medicare inpatient
payments, roughly 80% of evaluated hospitals receive one, and among those
penalized it averages about 0.44%. A readmission also costs money directly:
around $15,200 for an average 30-day readmission in 2018.

The catch, however, is that preventing one does not save the hospital $15,200. A
study across 119 VA hospitals put the real saving closer to $2,140 in variable
direct cost, because most hospital costs are fixed and a readmission also brings
revenue. The margin is thin, so a hospital cannot afford to intervene with
everyone.

That makes this a targeting problem rather than a prediction problem. Given a
patient being discharged today, are they likely enough to return to justify
spending something on them?

## The data

UCI Diabetes 130-US Hospitals, 1999 to 2008 (dataset 296), from Strack et al.
2014, BioMed Research International.

101,766 encounters, 71,518 patients, 50 columns. An encounter is a single
hospital stay, so one patient can appear many times. The most frequent patient in
this data appears 40 times.

The paper's inclusion criteria: inpatient encounters with a diabetes diagnosis, a
stay of 1 to 14 days, labs performed and medications administered.

The outcome is the `readmitted` column, where `<30` means the patient was
readmitted within 30 days.

## Cleaning

**Hidden missing values.** Several codes in `discharge_disposition_id` and
`admission_type_id` mean "not recorded" rather than carrying information: 18, 25
and 26 for discharge, 5, 6 and 8 for admission. As these are stored as ordinary
integers, `isna()` reports them as having a value and any null check passes over
them. 4,680 encounters have no recorded discharge, which is 4.6% of the data. I
documented this and left the rows in. See limitations.

**Patients who died.** 1,652 encounters have a discharge code of 11, 19, 20 or 21,
meaning the patient expired. The readmission rate in that group is 0. These
encounters were removed from the data as they were reporting the outcome rather
than predicting it. If these encounters were left in, the model would presume the
readmit to be 0 in other similar encounters where the discharge code was not
related to expiration of the patient. Removing these encounters left me with
100,114 encounters.

Doing so also removed 1,079 patients and took the patient count from 71,518 to
70,439.

**Prior encounters.** I built a `prior_encounters` feature with a cumulative count
within each patient after sorting, so it counts only visits that had already
happened. A simple total per patient would include visits from the future
relative to the row being predicted, which the model shouldn't see. The maximum
is 39.

**Age.** After cleaning the data and removing the patients who had ID codes
corresponding to them being expired, I grouped the data based on age brackets and
took the readmission rate.

I found that age was in the form of a range (0-10, 10-20 etc) and not a number,
which made pinning down the exact age of a patient hard.

Looking at how encounters are distributed across age, the upper middle brackets,
50-60 through 80-90, hold 81,555 of 100,114 encounters, which is 81% of the data.
Their readmission rates run from 9.8% to 12.4%, against a base readmission rate
of 11.3%.

The highest rate of any bracket is 20-30 at 14.3%, but that bracket holds only
1,650 encounters, 1.6% of the data, so the peak rests on very little.

Given these observations, I decided to not include age as a factor in my model.
This is because when compared against the base rate of 11.3%, no age bracket
stands out in a meaningful way that would impact the prediction.

Secondly, given that age is represented as age brackets, I would have to convert
all the text into numeric values using dummy variables, resulting in adding a lot
of complexity to the model to capture an effect that is equal to two or three
percentage points.

## Model

I used logistic regression with statsmodels (`smf.logit`), with four predictors:
`number_inpatient`, `time_in_hospital`, `number_diagnoses` and `num_medications`.

The model returns a probability of 30-day readmission for each encounter. Acting
on it means choosing a cutoff, and flagging everyone above that line.

**Splitting.** The 70,439 patients were shuffled and split 80/20, with every
encounter following its patient so that nobody appears on both sides. This
matters because one patient can own up to 40 encounters, and those rows are not
independent observations. They are one person recorded repeatedly. A random split
by row would put the same patient in both halves, and the model would be scored
partly on how well it had memorized individuals rather than on whether it had
learned anything about readmission.

The split produced 79,969 training rows and 20,145 test rows, with a readmission
rate of 11.25% in training and 11.70% in test. Patient overlap between the two
sets was verified to be zero.

**Coefficients** (training fit, all p < 0.001):

| term | coefficient | odds ratio |
| --- | --- | --- |
| intercept | -2.8909 |  |
| number_inpatient | 0.2788 | 1.32 |
| number_diagnoses | 0.0549 | 1.06 |
| time_in_hospital | 0.0187 | 1.02 |
| num_medications | 0.0061 | 1.01 |

Each prior inpatient visit multiplies the odds of readmission by about 1.32.
Pseudo R-squared is 0.033, which is low. Look at limitations.

## Results

Measured on the 20,145 held-out encounters, of which 2,357 were readmissions.

| cutoff | flagged | caught | precision | recall |
| --- | --- | --- | --- | --- |
| 0.50 | 65 | 33 | 50.8% | 1.4% |
| 0.40 | 142 | 53 | 37.3% | 2.2% |
| 0.30 | 318 | 114 | 35.8% | 4.8% |
| 0.25 | 552 | 173 | 31.3% | 7.3% |
| 0.20 | 1,050 | 299 | 28.5% | 12.7% |
| 0.15 | 2,529 | 601 | 23.8% | 25.5% |
| 0.113 | 6,286 | 1,082 | 17.2% | 45.9% |

Precision is the share of flagged patients who were readmitted. Recall is the
share of all readmissions that were flagged. Lowering the cutoff always raises
recall and lowers precision, because each additional patient flagged comes from a
group the model considered less likely to return.

Accuracy is not reported here, because predicting that nobody returns scores
88.7% and does nothing.

**Does it hold up out of sample?** Comparing precision on the training data
against the held-out patients:

| cutoff | train | test |
| --- | --- | --- |
| 0.50 | 50.2% | 50.8% |
| 0.40 | 44.8% | 37.3% |
| 0.30 | 39.3% | 35.8% |
| 0.25 | 33.8% | 31.3% |
| 0.20 | 28.3% | 28.5% |
| 0.15 | 22.2% | 23.8% |
| 0.113 | 17.2% | 17.2% |

The top rows are based on tiny samples. At 0.4 the test figure is 53 of 142
flagged and the margin of error is about 8 points, so the gap is noise rather
than a finding. At 0.2 the test figure is 299 of 1,050 with a margin of about 2.7
points, and the training figure of 28.3% sits inside it. At the cutoffs where the
sample is large enough to measure, precision on held-out patients is
indistinguishable from precision on the training data. Part of test running
slightly higher at the lower cutoffs is the test half's higher base rate rather
than the model.

## Recommendation

**Use a cutoff of 0.2.** That flags 1,050 of 20,145 encounters, about 52 patients
per 1,000 discharges, and catches 299 of 2,357 readmissions at 28.5% precision.

**Flag them for a guaranteed follow-up appointment within 7 days, not a phone
call.** A 2025 systematic review and meta-analysis in Annals of Internal Medicine
found that brief post-discharge contacts had no measurable effect on 30-day
readmissions across 7 randomized trials and 7,075 patients. A 2024 meta-analysis
in Preventing Chronic Disease found that outpatient follow-up visits were
associated with a 21% lower readmission risk, with a pooled adjusted effect of
0.79 (95% CI 0.69 to 0.91). The call is not the intervention. The appointment is.

**Why not go lower.** Jackson et al. (2015) found that early follow-up produces
almost nothing in low-risk patients and a great deal in high-risk ones: a 1.5
percentage point reduction in the lowest risk stratum against 19.1 points in the
highest, with the benefit concentrating above roughly 20% baseline readmission
risk. A cutoff of 0.15 puts the flagged group at 23.8%, the closest of any cutoff
to that floor. A cutoff of 0.2 gives 28.5%, with more margin.

**Why not go higher.** A cutoff of 0.3 is right more often, at 35.8%, but it
flags only 318 patients and misses 95% of the readmissions. At that point the
program is too small to move the hospital's readmission rate.

## Limitations

1. The data runs from 1999 to 2008. Discharge practice, length of stay and
readmission rates have all changed since.
2. The expired-patient removal depends on a discharge code, and 4,680 encounters
do not have one. An unknown number of patients who died remain in the data.
3. The effect sizes for follow-up come from published observational studies, not
from this dataset. Nothing here demonstrates that any intervention would have
prevented a readmission.
4. Pseudo R-squared is 0.033, so the model explains very little of the variation
in who returns. It works as a ranking tool, and the flagged group really does
readmit at 28.5% against a base of 11.3%, but it is not a reliable predictor
for any individual patient.
5. Four predictors were chosen by inspection. No claim is made that they are the
best four, and no feature selection was performed.
6. One dataset, 130 hospitals, no external validation.
7. The split was random by patient and not stratified, so the two halves differ by
0.45 percentage points in base readmission rate, 11.25% against 11.70%. That is
part of why test precision tracks slightly above training at the lower cutoffs.

## Repo contents

`diabetes_readmission.ipynb` loads the data, cleans it, builds the features, fits
the model and produces both threshold tables.

`diabetes_clean.csv` is the cleaned dataset: 100,114 encounters, 15 columns.

`IDS_mapping.csv` is the UCI code dictionary, used to look up what the discharge
and admission codes mean.

## References

Strack et al. (2014), *Impact of HbA1c Measurement on Hospital Readmission Rates*,
BioMed Research International.

Jackson, Shahsahebi, Wedlake, DuBard (2015), *Timeliness of Outpatient Follow-up*,
Annals of Family Medicine 13(2), 115-122.

Boggan et al. (2025), *Effectiveness of Synchronous Postdischarge Contacts on
Health Care Use and Patient Satisfaction*, Annals of Internal Medicine 178(2),
229-240.

CDC (2024), *Outpatient Follow-Up Visits and 30-Day All-Cause Readmission*,
Preventing Chronic Disease 21:240138.