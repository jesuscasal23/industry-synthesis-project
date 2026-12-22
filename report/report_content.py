"""Report text for module_summary (shared by the Word and PDF renderers)."""

C = lambda name: f"<font face='Courier'>{name}</font>"

# ---------- Overview and Industry Context ----------
P("Overview and Industry Context", "h1")
P("Hotels sell a product that expires every night: a room left empty tonight cannot be sold tomorrow. Cancellations "
  "make this hard to manage. In the data used here, 27.5% of bookings were cancelled, and the rate rose from 22.2% "
  "for arrivals between July 2015 and June 2016 to 31.9% for arrivals in 2017. Revenue managers respond with overbooking, deposits and reminders (Talluri "
  "&amp; van Ryzin, 2004), and each of these has a cost. An overbooked guest may arrive to find no room, and strict "
  "deposits can turn guests away.")
P("This project asks one question: can AI help a revenue manager act on likely cancellations while a person keeps the "
  "final decision? To test this, I built the <b>Booking Risk Assistant</b> for the manager of two hotels in Portugal. "
  "For each upcoming booking, it estimates the risk of cancellation, explains the score, and drafts one action for the "
  "manager to approve. It never cancels a booking, changes a price, or uses a guest's "
  "nationality. The data is the Hotel Booking Demand dataset (Antonio et al., 2019): 119,390 real bookings with "
  "arrivals between July 2015 and August 2017, downloaded from "
  "https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand.")
P("The problem suits AI because thousands of past bookings with known outcomes exist, and Antonio et al. (2017) "
  "showed that such records can be used to predict hotel cancellations for revenue management. The constraints are "
  "specific to hotels. Guest data is personal data under the GDPR, nationality is strongly linked to cancelling in "
  "this data, guest behaviour changes over time, and every wrong overbooking decision is felt by a real guest at the "
  "front desk.")

# ---------- Integration Rationale ----------
P("Integration Rationale", "h1")
P("The system combines four earlier projects, because each covers a step that the others cannot (Table 1). "
  "Project 2 found that 26.8% of the rows are exact "
  "duplicates and that almost every non-refundable booking was cancelled. Project 1 showed that impossible prices "
  "have to be removed before any analysis. These findings became the cleaning rules of the data layer, and Project "
  "2's cancellation rates with confidence intervals became a tool the agent can call.")
table(1, "How the Prior Projects Are Integrated", [
    ["Layer", "Prior project", "Reused method or finding", "New in this system"],
    ["Data layer", "P1, P2", "Removal of duplicates, impossible prices and empty bookings; rates with 95% CIs",
     "Leakage review of all columns; split by arrival date"],
    ["Risk model", "P3", "Pipeline, baseline comparison, threshold set on held-back data, group checks",
     "Model and risk bands chosen on a later period; nationality audit"],
    ["Agent", "P6", "Input guard, ReAct loop, deterministic tools, output validator, trace log",
     "Tools backed by the risk model; rules for numbers and policy; human approval always required"],
], "P1 = Project 1 (hotel search data workflow), P2 = Project 2 (statistical analysis of hotel bookings), "
   "P3 = Project 3 (machine learning on bank telemarketing), P6 = Project 6 (RefCheck reference-checking agent).",
   [0.95, 0.85, 2.35, 2.35])
P("Project 3 gave the modeling workflow. Its most important lesson was that a random split made the model look "
  "better than it was: when that model was trained on early calls and tested on later ones, recall fell from 0.613 "
  "to 0.331. Here I split by arrival date from the start, and chose the model and its thresholds on a later period "
  "than the training data. Project 3 also found large differences between age groups, so a group audit was planned "
  "from the start, this time for nationality.")
P("Project 6 gave the agent pattern: a language model that plans its steps in a ReAct-style loop (Yao et al., 2023), "
  "tools written as deterministic code, and checks in code before and after the model. In RefCheck, the validator worked in a scripted test but missed a real error, because it trusted the model's input. Here, it also checks every number against the tool results. "
  "Projects 4 and 5 are not part of the system, because their image models have no role in a booking decision. "
  "Project 4 does support one design choice, though: its model made some mistakes with at least 99% confidence. Here, "
  "a high risk score therefore leads to a review by a person, never to an automatic decision.")

# ---------- System Design and Technical Decisions ----------
P("System Design and Technical Decisions", "h1")
P("Figure 1 shows the architecture. The preparation part cleans the data and trains the model. The other part handles one request from the manager at a time.")
P("<b>Data layer.</b> The data layer removes 31,994 duplicates, 2 impossible prices and 166 bookings without "
  "guests, which leaves 87,228 bookings. It also drops columns that are only known later. Kaufman et al. (2012) "
  "describe this kind of leakage as information in the training data that would not be available when the model is "
  "used. None of the 7,306 bookings with a parking space was cancelled, and "
  "bookings that got a different room type were cancelled only 4.7% of the time. Both values are most likely set at "
  "arrival, so a model using them would look excellent in testing and fail in use.")
P("<b>Risk model.</b> The model is a random forest (Breiman, 2001) inside a scikit-learn pipeline. Bookings are "
  "split by arrival date: training up to June 2016, validation from July to December 2016, and the 2017 arrivals as "
  "the test set, which plays the role of upcoming bookings. I compared a baseline, logistic regression and eight "
  "forest settings on validation, and chose by average precision. This metric describes the top of a ranked list "
  "better than ROC-AUC when the classes are unequal (Saito &amp; Rehmsmeier, 2015). The hotel policy uses three "
  "risk bands, which were also set on validation. The medium band starts at the F1-best threshold (0.299). The high "
  "band starts at the lowest score at which at least 70% of the flagged validation bookings were cancelled (0.361).")
P("<b>Agent.</b> The agent receives a booking ID and an optional note from the manager. An input guard written in "
  "code rejects unknown bookings and requests to cancel, change prices or use nationality, and it flags "
  "instruction-like text. The model (gpt-4o-mini) then works with five tools: booking details, the score with its "
  "three strongest drivers, past cancellation rates by segment, the policy, and a final submit. The drivers are "
  "computed by setting each feature to its typical value and measuring how the score moves, so the explanation comes "
  "from the risk model, not from the language model. A validator then checks that the quoted score and band match "
  "the tool, that the action is allowed for the band, that no protected characteristic is mentioned, and that every "
  "number in the text appears in a tool result. Every draft needs the manager's approval, and every step is logged.")
figure("architecture.png", 1, "Architecture of the Booking Risk Assistant", 6.0,
       "Produced by architecture_diagram.py. Labels in brackets name the prior project each part comes from.")
P("<b>Assumptions, tradeoffs and boundaries.</b> The design assumes that every column the model uses is known "
  "when the booking is made, that recent bookings behave like past ones (the drift shows this only partly holds), "
  "and that a manager reviews every draft. Logistic regression would have been simpler and almost as good, but the choice "
  "had to be made on validation data alone. The language model adds a readable explanation at a cost of about 7,400 "
  "tokens and 8 seconds per booking. The system does not set prices, cancel bookings, use names or contact details, or decide anything on its own.")

# ---------- Ethical Considerations and Responsible AI ----------
P("Ethical Considerations and Responsible AI", "h1")
P("The central ethical question in this system is nationality. Portuguese bookings were cancelled more often in "
  "2017 (37.7% against 30.2% for guests from other countries), so using " + C("country") + " would improve the "
  "model: average precision would rise from 0.599 to 0.620. It would also mean scoring guests by where they come "
  "from. That is a clear case of the historical bias that Mehrabi et al. (2021) describe, where past patterns are turned into unequal treatment. "
  "It is also hard to justify under the GDPR's principle of data minimisation, because the gain is small (European "
  "Parliament &amp; Council of the European Union, 2016). The model therefore never sees " + C("country") + ", the "
  "risk service never returns it, and the guard rejects notes that mention it.")
P("Leaving nationality out did not make the groups equal (Figure 2). Through other columns, the model flags 25.7% "
  "of international bookings as high risk but only 16.4% of Portuguese ones, even though Portuguese bookings cancel "
  "more often. It also catches 50.5% of international cancellations, against 33.5% of Portuguese ones, so it fails "
  "the equal-opportunity test that Mehrabi et al. (2021) describe. In terms of harm, a high-risk flag can put a "
  "booking on the overbooking review list, and 40.8% of flagged international bookings were not cancelled, against "
  "23.0% of Portuguese ones. The cost of wrong flags therefore falls more on international guests.")
figure("origin_audit.png", 2, "High-Risk Flags and Recall by Guest Origin on the 2017 Test Bookings", 5.4,
       "Produced in integrated_system.ipynb, Section 4. Dark bars: the model in use, without nationality. Light bars: "
       "the same model with country added, for comparison only. Red diamonds: actual cancellation rate.")
P("Several safeguards respond to these risks. A person approves every action, in line with the GDPR's protection "
  "against decisions based solely on automated processing. The agent can only choose from four mild actions and "
  "cannot cancel or reprice. Every step is logged, so any recommendation can be traced back to its evidence. The NIST AI Risk Management Framework asks organisations to keep measuring "
  "and managing such risks after deployment (National Institute of Standards and Technology, 2023). Two measures "
  "follow from this audit: monitoring flag and error rates by guest origin every month, and capping how many "
  "bookings a week can enter the overbooking review.")

# ---------- Evaluation and Reflection ----------
P("Evaluation and Reflection", "h1")
P("Does the risk model rank bookings well?", "h2")
P("Yes, but it fell behind as cancelling became more common. On the 2017 test bookings, it ranks clearly better than "
  "the baseline (ROC-AUC 0.766, average precision 0.599 against a base rate of 0.319). The risk bands keep their "
  "order: 21.3% of low, 44.9% of medium and 62.2% of high-risk bookings were cancelled (Figure 3). In validation, "
  "however, 70.1% of the high band was cancelled. Logistic regression even had a slightly higher average precision on "
  "the test set (0.615). The model would need regular retraining as new outcomes come in.")
figure("risk_bands_test.png", 3, "Mean Risk Score and Actual Cancellation Rate per Risk Band, 2017 Test Bookings", 5.2,
       "Produced in integrated_system.ipynb, Section 3. Band limits were chosen on the 2016 validation period.")
P("Does the agent follow the rules?", "h2")
P("Not on its own; the checks in code are needed. I tested it on 14 scenarios and ran the eight normal ones three "
  "times. All five requests that had to be refused were rejected before the model was called, and the "
  "prompt-injection note was ignored. In all 25 drafts, every number came from a tool. But the agent suggested a "
  "reminder in 23 of the 24 normal drafts, whatever the risk. For low-risk bookings the policy does not allow this, "
  "and the agent got it wrong in 5 of 6 drafts. The validator caught all five. One case changed its action between "
  "runs even at temperature 0.")
P("The validator checks numbers, not reasoning. In one case the agent gave a special request as a reason to send a "
  "reminder, although the tool showed that it lowered the risk. The agent also quoted the 93% cancellation rate of "
  "non-refundable bookings without the caveat from Project 2 that this pattern is unexplained.")
P("Does it help the manager act?", "h2")
P("Partly. The ranking shows where to look, but the agent adds an explanation, not a better decision. It never chose "
  "the overbooking review, which the template baseline would choose for every high-risk booking. It stayed with the "
  "mildest action, as instructed. The workload was the most unexpected result: about 206 bookings a week fall into "
  "the high band, and up to 333 in the busiest week. That is far more than a manager can review, so the system would "
  "need a weekly cap or a ranking within the band.")
P("What did I learn from combining the projects?", "h2")
P("The weak points sit where the parts meet. The risk model's explanation is computed correctly, but the language "
  "model can still describe it the wrong way round. The data oddity found in Project 2 came back as confident "
  "evidence in the agent's text. The next steps would be to give each driver an explicit direction that the validator "
  "can check, to attach caveats to known oddities in the statistics tool, and to recalibrate the scores on recent "
  "months.")

# ---------- Professional Relevance ----------
P("Professional Relevance", "h1")
P("This project reflects how AI is used in practice: a model rarely works alone, and its value depends on the data "
  "checks before it and the controls after it. Building the system took the skills that industry AI roles ask for: "
  "checking real data, testing a model honestly over time, designing an agent with clear limits, and measuring where "
  "each part fails. In a hotel group, a revenue analyst or data scientist would own a tool like this, and their main "
  "decisions would be the ones shown here: which columns may be used, which threshold sets the workload, and which "
  "actions the system may draft.")
P("It also shows a habit that runs through the whole capstone: reporting results that are inconvenient, because "
  "knowing the limits makes responsible use possible.")

# ---------- References ----------
page_break()
P("References", "h1")
for r in [
    "Antonio, N., de Almeida, A., &amp; Nunes, L. (2017). Predicting hotel booking cancellations to decrease "
    "uncertainty and increase revenue. <i>Tourism &amp; Management Studies, 13</i>(2), 25–39. "
    "https://doi.org/10.18089/tms.2017.13203",
    "Antonio, N., de Almeida, A., &amp; Nunes, L. (2019). Hotel booking demand datasets. <i>Data in Brief, 22</i>, "
    "41–49. https://doi.org/10.1016/j.dib.2018.11.126",
    "Breiman, L. (2001). Random forests. <i>Machine Learning, 45</i>(1), 5–32. https://doi.org/10.1023/A:1010933404324",
    "European Parliament &amp; Council of the European Union. (2016). Regulation (EU) 2016/679 of the European "
    "Parliament and of the Council of 27 April 2016 on the protection of natural persons with regard to the "
    "processing of personal data and on the free movement of such data (General Data Protection Regulation). "
    "<i>Official Journal of the European Union, L 119</i>, 1–88. https://eur-lex.europa.eu/eli/reg/2016/679/oj",
    "Kaufman, S., Rosset, S., Perlich, C., &amp; Stitelman, O. (2012). Leakage in data mining: Formulation, "
    "detection, and avoidance. <i>ACM Transactions on Knowledge Discovery from Data, 6</i>(4), Article 15. "
    "https://doi.org/10.1145/2382577.2382579",
    "Mehrabi, N., Morstatter, F., Saxena, N., Lerman, K., &amp; Galstyan, A. (2021). A survey on bias and fairness in "
    "machine learning. <i>ACM Computing Surveys, 54</i>(6), Article 115. https://doi.org/10.1145/3457607",
    "National Institute of Standards and Technology. (2023). <i>Artificial intelligence risk management framework "
    "(AI RMF 1.0)</i> (NIST AI 100-1). U.S. Department of Commerce. https://doi.org/10.6028/NIST.AI.100-1",
    "Saito, T., &amp; Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when "
    "evaluating binary classifiers on imbalanced datasets. <i>PLOS ONE, 10</i>(3), Article e0118432. "
    "https://doi.org/10.1371/journal.pone.0118432",
    "Talluri, K. T., &amp; van Ryzin, G. J. (2004). <i>The theory and practice of revenue management</i>. Springer. "
    "https://doi.org/10.1007/b139000",
    "Yao, S., Zhao, J., Yu, D., Du, N., Shafran, I., Narasimhan, K., &amp; Cao, Y. (2023). ReAct: Synergizing reasoning "
    "and acting in language models. In <i>The Eleventh International Conference on Learning Representations (ICLR "
    "2023)</i>. https://arxiv.org/abs/2210.03629",
]:
    P(r, "ref")
