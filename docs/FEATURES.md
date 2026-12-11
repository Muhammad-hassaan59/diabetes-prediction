# Survey field reference

Generated from `ml/feature_spec.py`; do not edit this table as a second schema. All production defaults are null.

| Input | Label | Range / options | Source / interpretation |
|---|---|---|---|
| `HighBP` | Reported high blood pressure | 0 = No; 1 = Yes | `_RFHYPE5`. Ever told by a health professional. Pregnancy-only or borderline high blood pressure is not counted as Yes in the source-derived indicator. |
| `HighChol` | Reported high cholesterol | 0 = No; 1 = Yes | `TOLDHI2`. Ever told by a health professional that blood cholesterol was high. |
| `CholCheck` | Cholesterol checked within five years | 0 = No; 1 = Yes | `_CHOLCHK`. Yes means a cholesterol check within the preceding five years. |
| `BMI` | Body mass index | 10–100 kg/m² | `_BMI5`. BMI in kg/m². The accepted interval 10–100 is this project's input contract; observed data ranges are reported separately. |
| `Smoker` | Smoked at least 100 cigarettes in lifetime | 0 = No; 1 = Yes | `SMOKE100`. Lifetime smoking history; this is not a current-smoking question. |
| `Stroke` | History of stroke | 0 = No; 1 = Yes | `CVDSTRK3`. Ever told by a health professional that you had a stroke. |
| `HeartDiseaseorAttack` | Coronary heart disease or heart attack | 0 = No; 1 = Yes | `_MICHD`. Reported coronary heart disease or myocardial infarction (heart attack). |
| `PhysActivity` | Physical activity in the past 30 days | 0 = No; 1 = Yes | `_TOTINDA`. Exercise or physical activity outside your regular job during the past 30 days. |
| `Fruits` | Fruit at least once daily | 0 = No; 1 = Yes | `_FRTLT1`. The source-derived category counts fruit consumption one or more times per day. |
| `Veggies` | Vegetables at least once daily | 0 = No; 1 = Yes | `_VEGLT1`. The source-derived category counts vegetable consumption one or more times per day. |
| `HvyAlcoholConsump` | Heavy alcohol consumption (survey definition) | 0 = No; 1 = Yes | `_RFDRHV5`. Historical survey threshold: more than 14 drinks per week for men or more than 7 for women. This is an encoding definition, not drinking advice. |
| `AnyHealthcare` | Any healthcare coverage | 0 = No; 1 = Yes | `HLTHPLN1`. Any health coverage, including insurance, prepaid plans, or government programs. |
| `NoDocbcCost` | Unable to see a doctor because of cost | 0 = No; 1 = Yes | `MEDCOST`. Needed to see a doctor in the past 12 months but could not because of cost. |
| `GenHlth` | General health | 1 = Excellent; 2 = Very good; 3 = Good; 4 = Fair; 5 = Poor | `GENHLTH`. Self-reported overall health, from excellent to poor. |
| `MentHlth` | Days mental health was not good | 0–30 days | `MENTHLTH`. Number of days in the past 30 days; zero means none. |
| `PhysHlth` | Days physical health was not good | 0–30 days | `PHYSHLTH`. Number of days in the past 30 days; zero means none. |
| `DiffWalk` | Serious difficulty walking or climbing stairs | 0 = No; 1 = Yes | `DIFFWALK`. The source asks about serious difficulty walking or climbing stairs. |
| `Sex` | Sex as coded in the source dataset | 0 = Female; 1 = Male | `SEX`. Historical binary survey encoding, not a representation of gender identity. |
| `Age` | Age band | 1 = 18–24; 2 = 25–29; 3 = 30–34; 4 = 35–39; 5 = 40–44; 6 = 45–49; 7 = 50–54; 8 = 55–59; 9 = 60–64; 10 = 65–69; 11 = 70–74; 12 = 75–79; 13 = 80+ | `_AGEG5YR`. The first band is 18–24; subsequent bands span five years until 80+. |
| `Education` | Highest completed education | 1 = No schooling or kindergarten only; 2 = Grades 1–8; 3 = Grades 9–11; 4 = Grade 12 or GED; 5 = College 1–3 years / technical school; 6 = College 4+ years | `EDUCA`. Use the historical US survey categories; do not substitute local codes. |
| `Income` | Annual household income | 1 = Under $10,000; 2 = $10,000–under $15,000; 3 = $15,000–under $20,000; 4 = $20,000–under $25,000; 5 = $25,000–under $35,000; 6 = $35,000–under $50,000; 7 = $50,000–under $75,000; 8 = $75,000 or more | `INCOME2`. Total annual household income in historical US dollars (2015 survey bands); not Pakistani rupees or inflation-adjusted purchasing power. |
