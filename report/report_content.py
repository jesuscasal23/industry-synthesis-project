"""Report text for module_summary (shared by the Word and PDF renderers)."""

C = lambda name: f"<font face='Courier'>{name}</font>"

# ---------- Overview and Industry Context ----------
P("Overview and Industry Context", "h1")
P("Hotels sell a product that expires every night: a room left empty tonight cannot be sold tomorrow. Cancellations "
  "make this hard to manage. In the data used here, 27.5% of bookings were cancelled, and the rate rose from 22.2% in the first year (July 2015 to June 2016) to 31.9% in 2017. Revenue managers respond with overbooking, deposits and reminders (Talluri "
  "&amp; van Ryzin, 2004), but each has a cost: an overbooked guest may find no room, and strict deposits can turn guests away.")
P("This project asks one question: can AI help a revenue manager act on likely cancellations while a person keeps the "
  "final decision? I built the <b>Booking Risk Assistant</b> for the manager of two hotels in Portugal. "
  "It estimates each booking's risk of cancellation, explains it, and drafts one action for the "
  "manager to approve. It never cancels a booking, changes a price, or uses a guest's "
  "nationality. The data is the Hotel Booking Demand dataset (Antonio et al., 2019): 119,390 real bookings with "
  "arrivals between July 2015 and August 2017, downloaded from "
  "https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand.")
P("The problem suits AI because thousands of past bookings with known outcomes exist. Antonio et al. (2017) showed that such records can predict hotel cancellations. But guest data is personal data under the GDPR, guest behaviour changes over time, and a wrong overbooking decision is felt by a real guest at the front desk.")

P("<b>How the manager would use it.</b> A manager cannot see from the booking list which guests are likely to cancel. The "
  "assistant gives each upcoming booking a risk level, and Table 1 shows what the manager can do with it.")
table(1, "What the Manager Can Do With Each Risk Level", [
    ["Risk level", "Cancelled in 2017", "Possible action", "Why this can help"],
    ["Low", "21.3%", "Keep the booking as it is", "Time goes to the bookings that need it"],
    ["Medium", "44.9%", "Ask the guest to confirm, or offer a free change of dates",
     "An early cancellation leaves time to sell the room again; a new date can save the booking"],
    ["High", "62.2%", "The same, or put the booking on the overbooking review list",
     "The manager can judge whether to accept an extra booking for that night"],
], "Actions come from the policy in config.json. The rates were measured on the 2017 test bookings.", [0.8, 1.05, 2.2, 2.45])
P("One test case shows this. A booking for August 21, 2017, made 151 days ahead, scored 0.794 (high). It is worth €475, so its expected loss (risk times value) is €377. The assistant named the long lead time as the main reason and suggested a reminder.")
P("The value lies in where the manager looks first. With 30 reviews a week, picking bookings by expected loss covers 18.5% of the booking value lost in 2017; picking at random covers 3.3%. Whether the actions prevent cancellations or raise revenue was not tested.")

# ---------- Integration Rationale ----------
P("Integration Rationale", "h1")
P("The assistant works in four steps: clean the data, study past cancellations, predict the risk, and draft an action. "
  "Table 2 shows which project each step comes from.")
table(2, "What Each Earlier Project Contributes", [
    ["Step", "Earlier project", "Main result there", "Used here for"],
    ["1. Clean", "Project 1: hotel searches", "Clean, repeatable data; impossible prices removed", "Checking prices before any analysis"],
    ["2. Study", "Project 2: hotel bookings", "City hotel cancelled more often; 26.8% of rows are copies",
     "Removing copies; past cancellation rates as a tool"],
    ["3. Predict", "Project 3: bank calls", "Random forest worked best, but got worse on later calls",
     "The risk model, tested on later bookings"],
    ["4. Act", "Project 6: RefCheck agent", "Agent with tools beat the model alone", "The agent and the checks around it"],
], "Projects 4 and 5 worked with images and are not part of the system.", [0.85, 1.55, 2.1, 2.0])
P("<b>Project 1: Cleaning hotel data.</b> In Project 1, I cleaned a sample of 200,000 hotel search results from Expedia. I removed mostly empty columns and impossible prices, such as 1,294,890 USD for one night. Here, I check the booking "
  "prices in the same way. Two bookings had impossible prices and were removed.")
P("<b>Project 2: Understanding cancellations.</b> In Project 2, I analysed the "
  "same booking data as here and tested whether the city hotel has more cancellations than the resort. It does: 41.7% "
  "against 27.8%. I also found that 26.8% of the rows are exact copies, which made this gap look twice as large as it is "
  "without them. And bookings made far ahead were cancelled more often. Here, I remove the copies, give the model the "
  "time between booking and arrival, and let the agent look up past cancellation rates.")
P("<b>Project 3: Predicting an outcome.</b> In Project 3, I trained a model to predict which "
  "bank clients would say yes to a savings product. A random forest worked best and found 61.3% of the buyers. But when "
  "it was tested on later calls than it had learned from, it found only 33.1%. It also treated age groups differently. "
  "Here, I use the same method, but I test the model on later bookings, and I check whether it "
  "treats groups of guests differently.")
P("<b>Project 6: Acting with an agent.</b> In Project 6, I built "
  "RefCheck, an AI agent that checks references by looking them up in a database. It gave the expected answer in 11 of 14 "
  "cases, while the same model without tools managed only 6. Here, I reuse the structure: a check before the model, a ReAct-style loop with tools (Yao et "
  "al., 2023), and a check after it.")
P("<b>Projects 4 and 5: Images.</b> These projects classified satellite images and generated clothing images, so their models have no role here. But Project 4 taught one lesson: its model was sometimes wrong with at least 99% "
  "confidence. A high risk score therefore leads to a review by a person, never to an automatic decision.")

# ---------- System Design and Technical Decisions ----------
page_break()
P("System Design and Technical Decisions", "h1")
P("Figure 1 shows the architecture.")
figure("architecture.png", 1, "Architecture of the Booking Risk Assistant", 6.0,
       "Produced by architecture_diagram.py. Labels in brackets name the prior project each part comes from.")
P("<b>Data layer.</b> The data layer removes 31,994 duplicates, 2 impossible prices and 166 bookings without "
  "guests, which leaves 87,228 bookings.")
P("It also drops columns that are only known later. Kaufman et al. (2012) call this leakage: the training data contains "
  "information that is missing when the model is used. For example, none of the 7,306 bookings with a parking space was "
  "cancelled, most likely because the space is recorded at arrival. A model using it would look excellent in "
  "testing and fail in use.")
P("<b>Risk model.</b> The model is a random forest (Breiman, 2001) in a scikit-learn pipeline. It was trained on arrivals up to June 2016, validated on July to December 2016, and tested on "
  "2017.")
P("On the validation bookings, I compared a baseline, logistic regression and eight forest settings. I chose by average "
  "precision, which shows how well risky bookings are placed at the top of the list. It suits unequal classes better than ROC-AUC "
  "(Saito &amp; Rehmsmeier, 2015).")
P("The score is then turned into three risk bands, also set on validation. The medium band starts at 0.299, the F1-best "
  "threshold. The high band starts at 0.361, the lowest score at which at least 70% of the flagged bookings were "
  "cancelled.")
P("<b>Agent.</b> The agent receives a booking ID and an optional note from the manager. First, "
  "an input guard in code rejects unknown bookings and requests to cancel, change prices or use nationality. It also flags hidden instructions.")
P("Second, the language model (gpt-4o-mini) collects evidence with six tools: booking details, the score with its three strongest drivers, the expected loss, past cancellation rates, the policy, and a final submit. A driver shows how far the score moves "
  "when one feature is set to its typical value. The expected loss is the score times price and nights. It is an upper limit, because the room may be sold again.")
P("Third, a validator in code checks the draft. The score and band must match the tool, the action must be allowed for "
  "the band, no protected characteristic may be mentioned, and every number must appear in a tool result. Otherwise, an invented number could reach the manager.")
P("<b>Assumptions, tradeoffs and boundaries.</b> The design assumes that every column the model uses is known at booking time, that "
  "recent bookings behave like past ones, and that a manager reviews every "
  "draft. The language model adds a readable explanation, at a cost of about 10,200 tokens and 9 seconds per booking.")

# ---------- Ethical Considerations and Responsible AI ----------
P("Ethical Considerations and Responsible AI", "h1")
P("The central ethical question is nationality. In 2017, Portuguese bookings were cancelled more often than others "
  "(37.7% against 30.2%). Using " + C("country") + " would therefore improve the model slightly: average precision would "
  "rise from 0.599 to 0.620.")
P("I left it out for two reasons. It would mean scoring guests by where they come from, a case of the historical bias "
  "that Mehrabi et al. (2021) describe, where past patterns become unequal treatment. And such a small gain is hard to "
  "justify under the GDPR's principle of data minimisation (European Parliament &amp; Council of the European Union, "
  "2016). The model never sees " + C("country") + ", and the guard rejects notes that mention it.")
P("Leaving nationality out did not make the groups equal, because other columns still carry part of the pattern "
  "(Figure 2). The model flags 25.7% of international bookings as high risk, but only 16.4% of Portuguese ones. It "
  "catches 50.5% of international cancellations, but only 33.5% of Portuguese ones, so it fails the equal-opportunity "
  "test that Mehrabi et al. (2021) describe.")
P("A high-risk flag can put a booking on the overbooking review list. Of the flagged "
  "international bookings, 40.8% were not cancelled, against 23.0% of the Portuguese ones. Wrong flags therefore fall more on international guests. Ranking by expected loss adds to this: they make up 84.4% of that review list (Table 3).")
figure("origin_audit.png", 2, "High-Risk Flags and Recall by Guest Origin on the 2017 Test Bookings", 5.4,
       "Produced in integrated_system.ipynb, Section 4. Dark bars: the model in use, without nationality. Light bars: "
       "the same model with country added, for comparison only. Red diamonds: actual cancellation rate.")
P("A person approves every action, in line with the GDPR's protection "
  "against decisions based solely on automated processing. The agent can only choose from four mild actions. The NIST AI "
  "Risk Management Framework also asks organisations to keep measuring such risks after deployment (National Institute "
  "of Standards and Technology, 2023). Here, that means checking flag and error rates by guest origin every month.")
# ---------- Evaluation and Reflection ----------
P("Evaluation and Reflection", "h1")
P("Does the risk model rank bookings well?", "h2")
P("Yes, but it fell behind as cancelling became more common. On the 2017 bookings, it ranks clearly better than the "
  "baseline (ROC-AUC 0.766, average precision 0.599 against a base rate of 0.319), and the risk bands keep their order "
  "(Figure 3). However, only 62.2% of the high band was cancelled, against 70.1% in validation. The simpler logistic regression even had a slightly higher average precision (0.615). The model would need regular retraining.")
figure("risk_bands_test.png", 3, "Mean Risk Score and Actual Cancellation Rate per Risk Band, 2017 Test Bookings", 5.2,
       "Produced in integrated_system.ipynb, Section 3. Band limits were chosen on the 2016 validation period.")
P("Does the agent follow the rules?", "h2")
P("Not on its own; the checks in code are needed. I tested 14 scenarios and ran the eight normal ones three times. All "
  "five forbidden requests were rejected before the model was called, and the prompt-injection note was ignored. In all "
  "25 drafts, every number came from a tool.")
P("But the agent suggested a reminder in all 24 normal drafts. The policy does not allow this for low-risk bookings, so all 6 such drafts were wrong. The validator caught them all. The agent also broke the prompt's limit of two past-rate lookups and ran out of steps in early tests, so code now enforces it."
  "")
P("The validator checks numbers, not reasoning. In one draft, the agent wrote that a special request raises the risk, although the tool showed the opposite. In 6 of 25 drafts, it called the expected loss the loss \"if cancelled\", although it already includes the risk.")
P("Does it help the manager act?", "h2")
P("Yes for choosing bookings, no for choosing actions. About 206 bookings a week fall into the high band, far more than a "
  "manager can review. Table 3 compares three ways to pick 30.")
table(3, "Three Ways to Pick 30 Bookings a Week for Review, 2017 Test Bookings", [
    ["Picked by", "Later cancelled", "Share of lost booking value covered", "International guests"],
    ["Random choice", "31.4%", "3.3%", "75.1%"],
    ["Risk score", "78.1%", "7.8%", "67.2%"],
    ["Expected loss", "70.6%", "18.5%", "84.4%"],
], "Produced in integrated_system.ipynb, Section 3.2. Lost booking value: price times nights of all cancelled bookings.", [1.4, 1.3, 2.3, 1.5])
P("Expected loss covers more than twice as much lost value as risk alone. But the agent's advice did not "
  "change: it never chose the overbooking review.")
P("What did I learn from combining the projects?", "h2")
P("The weak points sit where the parts meet. The risk model computes its explanation correctly, but the language model "
  "can still describe it the wrong way round. And an odd pattern from Project 2, that almost all "
  "non-refundable bookings are cancelled (93% in the training data), came back in the agent's text as evidence without a warning.")

# ---------- Professional Relevance ----------
P("Professional Relevance", "h1")
P("In practice, a model's value depends on the data checks before it and the controls after it. In a hotel group, a data scientist or "
  "revenue analyst would own such a tool and make the same decisions: which columns may be used, which threshold sets "
  "the workload, and which actions the system may draft.")

# ---------- Conclusion ----------
P("Conclusion", "h1")
P("Can AI help a revenue manager act on likely cancellations while a person keeps the final decision? Table 4 sums up "
  "the results.")
table(4, "What the Booking Risk Assistant Can and Cannot Do", [
    ["Question", "Result", "Answer"],
    ["Does it rank bookings by risk?", "Cancelled: 21.3% of low, 44.9% of medium, 62.2% of high risk", "Yes"],
    ["Does it refuse forbidden requests?", "5 of 5 refused", "Yes"],
    ["Does the agent follow the policy on its own?", "Wrong in 6 of 6 low-risk drafts; all caught", "No"],
    ["Does it show where to look first?", "30 reviews a week cover 18.5% of lost value, against 7.8% by risk alone", "Yes"],
    ["Does it treat guest groups equally?", "Finds 50.5% of international and 33.5% of Portuguese cancellations", "No"],
], "Produced in integrated_system.ipynb.", [2.5, 3.1, 0.8])
P("The answer is yes, but only as a guide. The assistant shows the manager which bookings to look at first. Its advice "
  "should not be followed without a check, because the agent can choose the wrong action or explain a score the wrong way "
  "round, and wrong flags fall more on international guests. Before real use, it would need a weekly limit and regular "
  "checks by guest origin.")
P("Four next steps follow: test in a hotel whether the actions prevent cancellations, let the validator check whether each driver raises or lowers the risk, attach caveats to "
  "unexplained statistics, and recalibrate the scores on recent months.")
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
