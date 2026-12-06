"""SpA-Sentinel web app (Gradio), for hosting on Render.com or running locally.

    python app.py            # then open http://localhost:7860

The app wraps the same agent, models, safety rules, alert card and ROI model used by the
command-line tool (spa_sentinel/cli.py), so every number shown here is produced by the
package code. Visitors must accept a research-use notice before the tool is shown.

RESEARCH DEMONSTRATOR ONLY - synthetic data - not a medical device - not for clinical use.
"""
from __future__ import annotations

import pathlib
import os
import tempfile
import warnings

import gradio as gr
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from spa_sentinel import DISCLAIMER, __version__
from spa_sentinel.agent import SpASentinel, PLAIN
from spa_sentinel.card import make_card
from spa_sentinel.cli import load_models, metrics_table, PATIENT_A, EPISODE_A, ORGAN_A, TNFI_A
from spa_sentinel.models import m3_risk_12m, m4_explain
from spa_sentinel.roi import Assumptions, run as run_roi
from spa_sentinel.rules import check_drug_options
import webcharts as charts
from spa_sentinel import nhanes
from spa_sentinel import diary as diary_mod

# Train (or load cached) models once when the server starts. Training takes a few seconds.
TRAINED = load_models()
AGENT = SpASentinel(TRAINED)
# NHANES screening model: trained from data/nhanes/*.xpt if the build downloaded them.
NHANES = nhanes.load_or_train()

SITES = ["back", "joint", "urinary", "respiratory", "skin", "gut"]
BIOLOGICS = ["none", "TNFi", "IL-17i", "JAKi"]

CSS = """
.gradio-container {font-size: 17px !important; max-width: 1180px !important; margin: auto;}
#banner {background:#fff4e5; border:1px solid #f0b46b; border-radius:10px; padding:10px 14px;}
#verdict textarea {font-size: 19px !important; font-weight: 600;}
.summary textarea {font-family: ui-monospace, Menlo, Consolas, monospace !important; font-size: 15px !important;}
/* raised "3D" buttons: light face, darker bottom edge and a shadow; they lift on hover and press down on click */
button.jump {background: linear-gradient(#ffffff, #e6f3f1) !important; color: #0b4f4a !important;
  border: 1px solid #9cc9c4 !important; border-bottom: 5px solid #1f8a7a !important; border-radius: 12px !important;
  box-shadow: 0 4px 8px rgba(0,0,0,.16) !important; font-weight: 600 !important;
  transition: transform .08s, box-shadow .08s, background .15s;}
button.jump:hover {transform: translateY(-2px); background: linear-gradient(#ffffff, #d4ede9) !important;
  box-shadow: 0 8px 14px rgba(0,0,0,.22) !important;}
button.jump:active {transform: translateY(3px); border-bottom-width: 2px !important; box-shadow: 0 1px 2px rgba(0,0,0,.2) !important;}
/* the main action button on each page (Assess, Calculate...) gets the same 3D treatment in teal */
button.primary {border-bottom: 5px solid #0f5f54 !important; border-radius: 12px !important;
  box-shadow: 0 4px 8px rgba(0,0,0,.18) !important; transition: transform .08s, box-shadow .08s;}
button.primary:hover {transform: translateY(-2px); box-shadow: 0 8px 14px rgba(0,0,0,.24) !important;}
button.primary:active {transform: translateY(3px); border-bottom-width: 2px !important;}
button.card {min-height: 104px !important; white-space: pre-line !important; text-align: left !important;
  font-size: 16px !important; line-height: 1.35 !important;}
button.go3d {background: linear-gradient(#ff9a4d, #f36f12) !important; color: #fff !important;
  border: 1px solid #e0630c !important; border-bottom: 5px solid #b24c05 !important;}
button.go3d:hover {background: linear-gradient(#ffab66, #f57d26) !important;}
.navbar {gap: 6px !important; flex-wrap: wrap !important; margin-bottom: 6px;}
.navbar button {min-width: 96px !important; font-size: 15px !important; padding: 6px 8px !important;}
"""

# Shared Microsoft Form used for clinician evaluation of all the AI agent apps; this tool is pre-selected.
FEEDBACK_EMAIL = "muthu.ramachandran@forti5.tech"
FEEDBACK_FORM_URL = ("https://forms.cloud.microsoft/Pages/ResponsePage.aspx?id=avQQIp-I0UecSYeCHmv1UQ3bz4pAts1IrL2vItohW7FUM1FKN0JERjNON0lPSEpMWU5CSFVDSzY1VS4u"
                     "&r2f3eb0c5080a474b989b28d08591d169=%22SpA-Sentinel%22")


# Anonymous usage counting with GoatCounter (goatcounter.com): page visits and button clicks for each app,
# with no cookies and no personal data. Visits are counted as "<app>/home" and clicks as "<app>/click/<button label>".
GOATCOUNTER_URL = "https://muthu-ai-apps.goatcounter.com/count"


def usage_head(app_key: str) -> str:
    """Script tags for the page <head> that count visits and button clicks for this app."""
    return ("<script>window.goatcounter={path:function(p){return '" + app_key + "'+(p==='/'?'/home':p);}};"
            "document.addEventListener('click',function(e){var b=e.target.closest&&e.target.closest('button,a');"
            "if(!b||!window.goatcounter||!window.goatcounter.count)return;"
            "var t=(b.innerText||b.getAttribute('aria-label')||'').replace(/\\s+/g,' ').trim().slice(0,60);"
            "if(t)window.goatcounter.count({path:'" + app_key + "/click/'+t,title:t,event:true});});</script>"
            '<script data-goatcounter="' + GOATCOUNTER_URL + '" async src="https://gc.zgo.at/count.js"></script>')


def usage_blocks_kw(app_key: str) -> dict:
    """Gradio 4 and 5 take extra <head> tags in gr.Blocks(); Gradio 6 takes them in launch() (see usage_launch_patch)."""
    import inspect
    return {"head": usage_head(app_key)} if "head" in inspect.signature(gr.Blocks.__init__).parameters else {}


def usage_launch_patch(demo, app_key: str) -> None:
    """On Gradio 6, add the counting tags to every demo.launch() call, wherever the app is launched from."""
    import inspect
    if "head" not in inspect.signature(gr.Blocks.launch).parameters:
        return
    original = demo.launch

    def launch(*args, **kwargs):
        kwargs["head"] = (kwargs.get("head") or "") + usage_head(app_key)
        return original(*args, **kwargs)
    demo.launch = launch


# ---------------------------------------------------------------------------
# My blood test results: a shared widget (bloodtests.js, next to this file) that reads a PDF or photo of a
# blood test report, or typed numbers, and explains each result in plain English. It runs entirely in the
# user's browser: the report is never uploaded to this server, saved or sent anywhere.
_BLOODTESTS_JS = pathlib.Path(__file__).with_name("bloodtests.js")


def bloodtest_head() -> str:
    """The widget's script for the page head (empty if the file is missing, so the app still starts)."""
    try:
        code = _BLOODTESTS_JS.read_text(encoding="utf-8")
    except OSError:
        return ""
    return "<script>" + code.replace("</script", "<\\/script") + "\nBloodTests.autoMount();</script>"


def bloodtest_panel(app_key: str):
    """Place the widget here; the script in the page head fills it in when it appears on screen."""
    return gr.HTML(f'<div class="bt-root" data-app="{app_key}" style="--bt-accent:#B03A2E"></div>')


_usage_head_counting = usage_head


def usage_head(app_key: str) -> str:  # noqa: F811 - the counting tags plus the blood test widget
    return _usage_head_counting(app_key) + bloodtest_head()

# Shared video for all the AI agent apps: why AI agents, their benefits and safety, shown with Trust-Sentinel.
# Set to "" to hide the panel. Uses youtube-nocookie.com so no tracking cookies are set until the viewer presses play.
WHY_AGENTS_VIDEO_ID = "k60rONKJUDI"
# This app's own guided tour, shown open at the top of the Start page ("" hides it).
TOUR_VIDEO_ID = "PWUOHZ7Fzp8"


def video_html(video_id: str, title: str) -> str:
    """A responsive 16:9 YouTube player with a plain link underneath, in case a network blocks embedded video."""
    return ('<div style="max-width:760px;margin:0 auto"><div style="position:relative;padding-top:56.25%">'
            f'<iframe src="https://www.youtube-nocookie.com/embed/{video_id}?rel=0" title="{title}" loading="lazy" '
            'allow="encrypted-media; picture-in-picture; fullscreen" allowfullscreen '
            'style="position:absolute;inset:0;width:100%;height:100%;border:0;border-radius:10px"></iframe></div>'
            f'<p style="text-align:center">Cannot see the video? <a href="https://youtu.be/{video_id}" target="_blank" '
            'rel="noopener">Watch it on YouTube</a>.</p></div>')

CONSENT_TEXT = f"""
## SpA-Sentinel: research tool notice

SpA-Sentinel is a **research and teaching demonstrator** of an AI agent for ankylosing
spondylitis (axial spondyloarthritis). It accompanies the ABH 2027 paper by Muthu
Ramachandran.

- The four care-pathway models are built on **synthetic (made-up) data**. The early detection
  screening model uses public, anonymised US survey data (NHANES 2009-2010).
- It is **not a medical device** and has not been clinically validated.
- It must **not** be used to make decisions about real patients, and you must **not**
  enter real patient-identifiable information.
- Any treatment decision always needs a qualified clinician.
- Anonymous visit counts and button clicks are collected to see how the app is used (no cookies, no personal data).

By continuing, you confirm that you understand this is a research tool and will use it only
for research, teaching or evaluation.

<small>Version {__version__}</small>
"""


# ---------------------------------------------------------------- helpers
def _rule_table(report) -> pd.DataFrame:
    order = {"STOP": 0, "WARN": 1, "INFO": 2}
    rows = sorted(report.results, key=lambda r: order[r.level])
    return pd.DataFrame([[r.level, r.code, r.message] for r in rows], columns=["Level", "Rule", "What it means"])


def _plain_driver(f, s, v) -> str:
    if f == "crp_log":
        v = float(np.exp(v))
    return f"{PLAIN.get(f, f)} = {v:.1f} " + ("raises" if s > 0 else "lowers") + " the chance of response"


# ---------------------------------------------------------------- tab 1: raised CRP
def assess(pid, crp, remission, flare, temp, hr, wbc, rr, sbp, site, nitrites, leukocytes, blood, upcr,
           basdai_rise, back_pain, biologic, ibd, egfr, calpro, gut_sym, abx2y, il17, hlab27, nsaid_y):
    if remission <= 0 or flare <= 0:
        raise gr.Error("Usual CRP values must be above zero.")
    patient = dict(patient_id=pid or "patient", biologic=biologic, crp_remission=remission,
                   crp_flare_typical=flare, ibd=int(ibd), egfr=egfr, tb_screened=True)
    episode = dict(crp=crp, temp_c=temp, heart_rate=hr, wbc=wbc, resp_rate=rr, systolic_bp=sbp, site=site,
                   urine_nitrites=int(nitrites), urine_leukocytes=int(leukocytes), urine_blood=int(blood),
                   urine_pcr=upcr, basdai_rise=basdai_rise, inflammatory_back_pain=int(back_pain))
    organ = dict(faecal_calprotectin=max(calpro, 1), gut_symptoms=int(gut_sym), antibiotic_courses_2y=abx2y,
                 on_il17i=int(il17), hla_b27=int(hlab27), urine_pcr=max(upcr, 1), nsaid_years=nsaid_y, egfr=egfr)
    rep = AGENT.assess_raised_crp(patient, episode, organ)
    summary = AGENT.summary(rep)
    risk = pd.DataFrame([["New inflammatory bowel disease (IBD)", f"{rep['organ_risk_12m']['ibd']:.1%}"],
                         ["Kidney involvement", f"{rep['organ_risk_12m']['kidney']:.1%}"]],
                        columns=["12-month risk (model M3)", "Estimate"])
    gauge = (f"Infection probability (model M2): **{rep['p_infection']:.2f}**  \n"
             f"Safety cut-off (catches about 98 in 100 infections): {rep['threshold']:.2f}  \n"
             f"This CRP is **{'within' if rep['in_personal_flare_range'] else 'outside'}** this patient's usual flare range.")
    figs = (charts.crp_range(remission, flare, crp), charts.infection_bar(rep["p_infection"], rep["threshold"]),
            charts.organ_risk(rep["organ_risk_12m"]["ibd"], rep["organ_risk_12m"]["kidney"]))
    return (rep["verdict"], gauge, *figs, _rule_table(rep["rules"]), risk, summary)


def load_patient_a():
    e, o, p = EPISODE_A, ORGAN_A, PATIENT_A
    return ["Patient A", e["crp"], p["crp_remission"], p["crp_flare_typical"], e["temp_c"], e["heart_rate"], e["wbc"],
            e["resp_rate"], e["systolic_bp"], e["site"], bool(e["urine_nitrites"]), bool(e["urine_leukocytes"]),
            bool(e["urine_blood"]), o["urine_pcr"], e["basdai_rise"], bool(e["inflammatory_back_pain"]), p["biologic"],
            bool(p["ibd"]), p["egfr"], o["faecal_calprotectin"], bool(o["gut_symptoms"]), o["antibiotic_courses_2y"],
            bool(o["on_il17i"]), bool(o["hla_b27"]), o["nsaid_years"]]


def load_sepsis_case():
    v = load_patient_a()
    v[0] = "Patient A (sepsis signs)"
    v[4], v[5], v[6] = 38.9, 118, 15.8
    return v


# ---------------------------------------------------------------- tab 0: early detection
def early(age, sex, pain3m, onset_age, insidious, stiff30, rest, night, exercise, nsaid, buttock, alt_buttock,
          heel, uveitis, ibd, psoriasis, family, arthritis, hla_b27, crp):
    rule = nhanes.nice_ng65(dict(
        back_pain_over_3m=pain3m, onset_before_45=onset_age < 45, onset_before_35=onset_age < 35,
        night_waking=night, buttock_pain=buttock or alt_buttock, better_with_movement=exercise, nsaid_48h=nsaid,
        family_history=family, arthritis=arthritis, enthesitis=heel, psoriasis=psoriasis, hla_b27=hla_b27))
    head = ("### " + ("REFER to rheumatology" if rule["refer"] else "Do not refer yet") + "\n\n" + rule["reason"]
            + "\n\n*NICE guideline NG65 (spondyloarthritis). This rule always wins over the model.*")
    p = nhanes.screen(NHANES, dict(
        age=age, male=int(sex == "Male"), back_pain_3m=int(pain3m), onset_before_45=int(onset_age < 45),
        insidious_onset=int(insidious), morning_stiffness_30=int(stiff30), worse_with_rest=int(rest),
        night_waking=int(night), better_with_exercise=int(exercise), nsaid_response=int(nsaid),
        alternating_buttock=int(alt_buttock), heel_pain=int(heel), uveitis=int(uveitis), ibd=int(ibd),
        crp_mg_l=max(crp, 0)))
    if p is None:
        model_md = ("**NHANES model:** not available on this server yet (the NHANES files were not downloaded). "
                    "The NICE rule above still works.")
        fig2 = None
    else:
        model_md = (f"**NHANES model:** chance of doctor-diagnosed AS **{p:.1%}**, against "
                    f"{NHANES['prevalence']:.1%} in NHANES adults. Trained on real public data "
                    f"({NHANES['n']:,} adults, {NHANES['cases']} with AS); cross-validated AUROC "
                    f"{NHANES['auroc']:.2f}. HLA-B27 is not in the model (that NHANES file is restricted).")
        fig2 = charts.screen_bar(p, NHANES["prevalence"])
    return head, charts.nice_checklist(rule["met"], nhanes.NICE_CRITERIA), model_md, fig2


# ---------------------------------------------------------------- tab 2: flare outlook
def flare(crp, baseline, crp_change, basdai, basdai_change, sleep, steps, weeks_since, on_bio, low_crp):
    if baseline <= 0:
        raise gr.Error("Usual CRP when well must be above zero.")
    row = dict(crp=crp, crp_ratio_baseline=crp / baseline, crp_slope=crp_change, basdai=basdai,
               basdai_slope=basdai_change, sleep_h=sleep, steps=steps, weeks_since_flare=min(weeks_since, 52),
               on_biologic=int(on_bio), low_crp_phenotype=int(low_crp))
    p = AGENT.flare_outlook(row)
    if p >= 0.5:
        msg = "High chance of a flare in the next 14 days: consider an early review or advice call."
    elif p >= 0.25:
        msg = "Moderate chance of a flare: keep monitoring and remind the patient how to get help."
    else:
        msg = "Low chance of a flare in the next 14 days."
    return (f"### Chance of a flare in the next 14 days: {p:.0%}\n\n{msg}\n\n*Model M1 (XGBoost), synthetic data.*",
            charts.flare_gauge(p))


# ---------------------------------------------------------------- tab 3: drug choice
def drugs(age, sex_male, bmi, crp, basdai, spinal_pain, basfi, duration, pglobal, biologic, ibd, uveitis,
          egfr, tb, cv_high):
    patient = dict(age=age, biologic=biologic, ibd=int(ibd), uveitis_history=int(uveitis), egfr=egfr,
                   tb_screened=bool(tb), cv_risk_high=bool(cv_high))
    rules = check_drug_options(patient)
    row = dict(age=age, sex_male=int(sex_male == "Male"), bmi=bmi, crp=max(crp, 0.1), basdai=basdai,
               basdai_q2_spinal_pain=spinal_pain, basfi=basfi, disease_duration_y=duration, patient_global=pglobal)
    p, contrib = m4_explain(TRAINED["m4"], row)
    text = (f"### Chance of a good response to a TNF inhibitor at 12 weeks: {p:.0%}\n\n"
            "**Main reasons (SHAP explanation):**\n\n" + "\n".join(f"- {_plain_driver(*c)}" for c in contrib)
            + "\n\n*Model M4 (XGBoost with SHAP), synthetic data. The agent never prescribes: "
              "any change needs sign-off by the rheumatology team.*")
    tbl = _rule_table(rules) if rules.results else pd.DataFrame([["-", "-", "No drug-choice rules fired."]],
                                                                columns=["Level", "Rule", "What it means"])
    return text, charts.shap_bars(contrib), tbl


# ---------------------------------------------------------------- tab 4: alert card
def card(remission, flare_typ, biologic, contact):
    path = os.path.join(tempfile.mkdtemp(), "inflammation_alert_card.png")
    make_card(dict(crp_remission=remission, crp_flare_typical=flare_typ, biologic=biologic),
              contact or "advice line (demo)", path)
    return path, path


# ---------------------------------------------------------------- tab 5: ROI
def roi(patients, trusts, abx_avoided, admit_avoided, ae_avoided, minutes, years):
    r = run_roi(Assumptions(patients=int(patients), trusts_sharing=int(trusts), abx_avoided=abx_avoided / 100,
                            admit_avoided=admit_avoided / 100, ae_avoided=ae_avoided / 100,
                            minutes_saved_per_pt=minutes, years=int(years)))
    items = pd.DataFrame([[k, f"£{v:,.0f}"] for k, v in r["items"].items()] +
                         [["Annual benefit (full year)", f"£{r['annual_benefit']:,.0f}"]],
                         columns=["Benefit", "Per year"])
    yearly = pd.DataFrame({"Year": [f"Year {i+1}" for i in range(int(years))],
                           "Benefit": [f"£{b:,.0f}" for b in r["benefits"]],
                           "Cost": [f"£{c:,.0f}" for c in r["costs"]],
                           "Cumulative net": [f"£{n:,.0f}" for n in r["cumulative_net"]]})
    be = f"year {r['breakeven_year']}" if r["breakeven_year"] else f"not within {int(years)} years"
    head = f"### {int(years)}-year return on investment: {r['roi']:.0%}  ·  Break-even: {be}"
    return head, charts.roi_chart(r["benefits"], r["costs"], r["cumulative_net"]), items, yearly


def diary_run(table, flags):
    """Flare diary tab: early-warning level, reasons, advice, chart and a summary for the clinical team."""
    df = diary_mod.tidy(table)
    keys = [k for k, (label, _) in diary_mod.RED_FLAGS.items() if label in (flags or [])]
    r = diary_mod.assess(df, keys)
    colour = {"Low": "🟢", "Watch": "🟠", "High": "🔴", "In a flare": "🔴", "Not enough data": "⚪"}[r.level]
    md = f"## {colour} Early-warning level: {r.level}\n"
    if r.urgent:
        md += "\n### ⚠️ Get help now for the red flags you ticked\n" + "\n".join(f"- **{u}**" for u in r.urgent) + "\n"
    md += "\n**What the diary shows** (latest day compared with your own usual level):\n" + "\n".join(f"- {w}" for w in r.reasons)
    if r.advice:
        md += "\n\n**What you can do**\n" + "\n".join(f"- {a}" for a in r.advice)
    md += ("\n\n<small>How this works: a points score built from the changes seen the day before a flare in daily "
           "diaries of people with axial SpA (Project Nightingale, Bath): more pain, more fatigue, more "
           "anti-inflammatory use and less exercise. It is general information, not personal medical advice.</small>")
    fig = charts.diary_chart(df) if len(df) else None
    return md, fig, diary_mod.clinician_summary(df, r)


def feedback_text(role, useful, clear, trust, best, missing, would_use):
    """Plain-text evaluation for people who cannot open Microsoft Forms."""
    return (f"Subject: SpA-Sentinel evaluation feedback\n\nRole: {role}\nUsefulness (1-5): {useful}\n"
            f"Clarity (1-5): {clear}\nTrust in its advice (1-5): {trust}\nMost useful feature: {best}\n"
            f"What a real tool would need / what is missing: {missing}\n"
            f"Would you use a validated version in practice? {would_use}\n\n"
            f"Please copy this text and email it to {FEEDBACK_EMAIL}. Thank you.")


START_MD = f"""
### User guide

**What it is.** SpA-Sentinel is a research demonstration of an AI agent for ankylosing spondylitis (AS), also
called axial spondyloarthritis. It follows the patient along the care pathway: **spotting the disease early →
reading a raised CRP blood test correctly → forecasting flares → watching for spread to the gut and kidneys →
choosing a drug safely**. Each step explains its result in plain English, and hard safety rules always override
the AI. **It never prescribes: any change to treatment needs a clinician's sign-off.**

| Feature | What it does | Try this |
|---|---|---|
| Early detection | applies the NICE NG65 referral rule and a screening model trained on public NHANES data | press *Check*, then tick *Buttock pain* and check again |
| Raised CRP check | compares today's CRP with the patient's **own** usual range and gives the chance of infection (model M2) | load *Patient A*, then *Patient A with sepsis signs* |
| Organ-spread risk | 12-month risk of new bowel disease (IBD) or kidney involvement (model M3) | shown under the CRP check |
| Flare outlook | chance of a flare in the next 14 days from a weekly check-in (model M1) | move the BASDAI slider up to 7 |
| Flare diary | daily pain, fatigue, stiffness, sleep, painkillers and exercise compared with your own usual level; early warning, self-care advice, red flags and a summary for your team | load *Flare building*, then *In a flare* |
| Drug choice | chance of a good response to a TNF inhibitor, the reasons behind it, and safety checks (model M4) | tick *Has IBD* or untick TB screening |
| Alert card | a wallet card telling A&E and GP staff the patient's usual CRP | press *Make card* |
| ROI calculator | costs and savings for an NHS trust over several years | set *Trusts sharing the build cost* to 3 |
| Model evidence | how well each model scored on held-out data | read the table |

### How to evaluate it in 10 minutes (or use the orange buttons above)
1. Press **Raised CRP: flare or infection?** Read the verdict, the CRP chart and the plain-English summary.
2. Press **See a safety rule beat the AI**: with sepsis signs, the safety rule overrides the model.
3. Open **Early detection** and check how the NICE criteria change the referral advice.
4. Try **Flare outlook**, **Drug choice** and **Alert card**, changing a few values yourself.
5. Look at **Model evidence** and the **ROI calculator**.
6. Tell us what you think in the **Evaluate** tab (a short anonymous Microsoft Form).

**Words used.** *CRP*: a blood test for inflammation. *BASDAI*: a 0-10 score of how active AS is.
*Biologic*: an injected drug that calms the immune system (TNF, IL-17 or JAK inhibitors).
*eGFR*: a measure of kidney function. *AUROC*: how well a model separates two groups (0.5 is chance, 1.0 perfect).

{DISCLAIMER}
"""


# ---------------------------------------------------------------- UI
with gr.Blocks(title="SpA-Sentinel - AS AI agent (research demo)", **usage_blocks_kw("spa-sentinel")) as demo:
    usage_launch_patch(demo, "spa-sentinel")
    with gr.Column(visible=True) as consent_box:
        gr.Markdown(CONSENT_TEXT)
        agree = gr.Checkbox(label="I understand this is a research tool and will not use it for real patient care.")
        enter = gr.Button("Continue to SpA-Sentinel", variant="primary")
        consent_msg = gr.Markdown()

    with gr.Column(visible=False) as app_box:
        gr.Markdown("# SpA-Sentinel\n**AI agent for ankylosing spondylitis: flare forecasting, flare-or-infection "
                    "checks for a raised CRP, organ-spread risk and drug-choice support.**")
        gr.Markdown(f"⚠️ {DISCLAIMER}", elem_id="banner")
        if WHY_AGENTS_VIDEO_ID:
            with gr.Accordion("▶ Why AI agents? Benefits and safety, with Trust-Sentinel", open=False):
                gr.HTML(video_html(WHY_AGENTS_VIDEO_ID, "Why AI agents? Benefits and safety, with Trust-Sentinel"))

        with gr.Row(elem_classes=["navbar"]):
            nav = {k: gr.Button(lbl, size="sm", min_width=90, elem_classes=["jump"]) for k, lbl in
                   [("start", "🏠 Start"), ("early", "🔎 Detect"), ("crp", "🩸 CRP"),
                    ("flare", "📈 Flare"), ("diary", "📓 Diary"), ("drug", "💊 Drugs"), ("card", "🪪 Card"), ("roi", "💷 ROI"),
                    ("perf", "📊 Evidence"), ("fb", "💬 Evaluate")]}
        with gr.Tabs(selected="start") as tabs:
            with gr.Tab("1. Start here", id="start"):
                gr.Markdown("## Start here\n**Press a button to jump straight to a feature**, or scroll down for the "
                            "user guide. The bar at the top jumps to any feature from any page.")
                if TOUR_VIDEO_ID:
                    with gr.Accordion("▶ New here? Watch the guided tour (under 2 minutes)", open=True):
                        gr.HTML(video_html(TOUR_VIDEO_ID, "SpA-Sentinel: guided tour"))
                with gr.Row():
                    q_a = gr.Button("▶ Raised CRP: flare or infection?\nPatient A from the paper, assessed in one click",
                                    elem_classes=["jump", "card", "go3d"])
                    q_sep = gr.Button("▶ See a safety rule beat the AI\nPatient A with sepsis signs",
                                      elem_classes=["jump", "card", "go3d"])
                    q_early = gr.Button("▶ Early detection check\nShould a person with back pain be referred?",
                                        elem_classes=["jump", "card", "go3d"])
                with gr.Row():
                    c_early = gr.Button("🔎 Early detection\nNICE referral rule and NHANES screening model", elem_classes=["jump", "card"])
                    c_crp = gr.Button("🩸 Raised CRP check\nJudge a CRP against the patient's own usual level", elem_classes=["jump", "card"])
                    c_flare = gr.Button("📈 Flare outlook\nChance of a flare in the next 14 days", elem_classes=["jump", "card"])
                with gr.Row():
                    c_drug = gr.Button("💊 Drug choice\nSafety checks and the reasons behind a response estimate", elem_classes=["jump", "card"])
                    c_card = gr.Button("🪪 Alert card\nA wallet card for A&E and GP staff", elem_classes=["jump", "card"])
                    c_roi = gr.Button("💷 ROI calculator\nCosts and savings for an NHS trust", elem_classes=["jump", "card"])
                with gr.Row():
                    c_perf = gr.Button("📊 Model evidence\nHow well each model scored", elem_classes=["jump", "card"])
                    c_fb = gr.Button("💬 Evaluate this tool\nShort anonymous form for clinicians", elem_classes=["jump", "card"])
                    c_about = gr.Button("ℹ️ About\nHow it works, code and licence", elem_classes=["jump", "card"])
                with gr.Row():
                    c_diary = gr.Button("📓 Flare diary (new)\nDaily symptoms, early warning of a flare, self-care advice and a summary for your team",
                                        elem_classes=["jump", "card", "go3d"])
                gr.Markdown(START_MD)

            with gr.Tab("🩸 My blood tests", id="blood"):
                bloodtest_panel("spa-sentinel")
            with gr.Tab("2. Early detection", id="early"):
                gr.Markdown("For a person with back pain who has **not** been diagnosed: should they be referred to "
                            "rheumatology? Uses the NICE NG65 referral criteria, plus a screening model trained on "
                            "real public data from the US NHANES 2009-2010 survey.")
                with gr.Row():
                    with gr.Column():
                        e_age = gr.Number(label="Age", value=32)
                        e_sex = gr.Radio(["Male", "Female"], value="Male", label="Sex")
                        e_pain = gr.Checkbox(label="Back pain almost daily for more than 3 months", value=True)
                        e_onset = gr.Number(label="Age when back pain started", value=26)
                        e_ins = gr.Checkbox(label="Pain came on gradually", value=True)
                        e_crp = gr.Number(label="CRP (mg/L), if known", value=8)
                        e_b27 = gr.Radio(["unknown", "positive", "negative"], value="unknown", label="HLA-B27 test")
                    with gr.Column():
                        e_stiff = gr.Checkbox(label="Morning stiffness over 30 minutes", value=True)
                        e_rest = gr.Checkbox(label="Pain worse with rest")
                        e_night = gr.Checkbox(label="Woken by pain in the second half of the night", value=True)
                        e_ex = gr.Checkbox(label="Pain improves with movement or exercise", value=True)
                        e_nsaid = gr.Checkbox(label="Pain improves within 48 h of anti-inflammatory painkillers")
                        e_butt = gr.Checkbox(label="Buttock pain")
                        e_alt = gr.Checkbox(label="Buttock pain that switches sides")
                    with gr.Column():
                        e_heel = gr.Checkbox(label="Heel or Achilles pain (enthesitis)")
                        e_uv = gr.Checkbox(label="Iritis or uveitis (eye inflammation)")
                        e_ibd = gr.Checkbox(label="Crohn's disease or ulcerative colitis")
                        e_pso = gr.Checkbox(label="Psoriasis")
                        e_fam = gr.Checkbox(label="Parent or sibling with spondyloarthritis")
                        e_arth = gr.Checkbox(label="Current or past arthritis")
                e_btn = gr.Button("Check for early signs of axial SpA", variant="primary")
                e_head = gr.Markdown()
                e_plot1 = gr.Plot(label="NICE referral criteria")
                e_model = gr.Markdown()
                e_plot2 = gr.Plot(label="Screening model (NHANES)")
                early_inputs = [e_age, e_sex, e_pain, e_onset, e_ins, e_stiff, e_rest, e_night, e_ex, e_nsaid, e_butt,
                                e_alt, e_heel, e_uv, e_ibd, e_pso, e_fam, e_arth, e_b27, e_crp]
                e_btn.click(early, early_inputs, [e_head, e_plot1, e_model, e_plot2])

            with gr.Tab("3. Raised CRP check", id="crp"):
                gr.Markdown("Use this when a patient with AS has a raised CRP (blood test for inflammation), for example "
                            "in A&E or at the GP. The agent judges the result against the patient's **own** usual CRP, "
                            "runs the safety rules, and says whether a flare or an infection is more likely.")
                with gr.Row():
                    b_a = gr.Button("Load Patient A (from the paper)")
                    b_s = gr.Button("Load Patient A with sepsis signs")
                with gr.Row():
                    with gr.Column():
                        gr.Markdown("**Patient**")
                        pid = gr.Textbox(label="Patient label (no real names)", value="Patient A")
                        remission = gr.Number(label="Usual CRP when well (mg/L)", value=6)
                        flare_typ = gr.Number(label="Usual CRP in a flare (mg/L)", value=32)
                        biologic = gr.Dropdown(BIOLOGICS, value="TNFi", label="Biologic or targeted drug")
                        ibd = gr.Checkbox(label="Has inflammatory bowel disease (IBD)")
                        egfr = gr.Number(label="eGFR (kidney function)", value=88)
                    with gr.Column():
                        gr.Markdown("**Today's results**")
                        crp = gr.Number(label="CRP today (mg/L)", value=36)
                        temp = gr.Number(label="Temperature (°C)", value=37.1)
                        hr = gr.Number(label="Heart rate (beats/min)", value=82)
                        wbc = gr.Number(label="White cell count (×10⁹/L)", value=8.6)
                        rr = gr.Number(label="Breathing rate (per min)", value=16)
                        sbp = gr.Number(label="Systolic blood pressure (mmHg)", value=124)
                    with gr.Column():
                        gr.Markdown("**Symptoms and urine**")
                        site = gr.Dropdown(SITES, value="urinary", label="Main symptom site")
                        back_pain = gr.Checkbox(label="Inflammatory back pain", value=True)
                        basdai_rise = gr.Number(label="Rise in disease activity score (BASDAI points)", value=1.6)
                        nitrites = gr.Checkbox(label="Urine nitrites positive")
                        leukocytes = gr.Checkbox(label="Urine white cells positive")
                        blood = gr.Checkbox(label="Blood in urine", value=True)
                        upcr = gr.Number(label="Urine protein:creatinine ratio (mg/mmol)", value=34)
                with gr.Accordion("Organ-spread risk factors (for the 12-month risk estimate)", open=False):
                    with gr.Row():
                        calpro = gr.Number(label="Faecal calprotectin (µg/g)", value=70)
                        gut_sym = gr.Checkbox(label="Gut symptoms")
                        abx2y = gr.Number(label="Antibiotic courses in last 2 years", value=3)
                        il17 = gr.Checkbox(label="On an IL-17 inhibitor")
                        hlab27 = gr.Checkbox(label="HLA-B27 positive", value=True)
                        nsaid_y = gr.Number(label="Years on anti-inflammatory painkillers (NSAIDs)", value=8)
                run_btn = gr.Button("Assess this CRP", variant="primary")
                verdict = gr.Textbox(label="Overall verdict", elem_id="verdict", lines=2)
                gauge = gr.Markdown()
                plot_crp = gr.Plot(label="Today's CRP against this patient's own usual range")
                with gr.Row():
                    plot_inf = gr.Plot(label="Flare or infection?")
                    plot_org = gr.Plot(label="Organ-spread risk")
                rules_out = gr.Dataframe(label="Safety rules (these always win over the models)", wrap=True)
                risk_out = gr.Dataframe(label="Organ-spread risk", wrap=True)
                summary_out = gr.Textbox(label="Plain-English summary for the clinician", lines=16, elem_classes="summary")
                crp_inputs = [pid, crp, remission, flare_typ, temp, hr, wbc, rr, sbp, site, nitrites, leukocytes, blood,
                              upcr, basdai_rise, back_pain, biologic, ibd, egfr, calpro, gut_sym, abx2y, il17, hlab27, nsaid_y]
                run_btn.click(assess, crp_inputs, [verdict, gauge, plot_crp, plot_inf, plot_org, rules_out, risk_out, summary_out])
                b_a.click(load_patient_a, None, crp_inputs)
                b_s.click(load_sepsis_case, None, crp_inputs)

            with gr.Tab("4. Flare outlook", id="flare"):
                gr.Markdown("Weekly check-in: how likely is a flare (a spell of worse pain and stiffness) in the next 14 days?")
                with gr.Row():
                    with gr.Column():
                        f_crp = gr.Number(label="CRP this week (mg/L)", value=9)
                        f_base = gr.Number(label="Usual CRP when well (mg/L)", value=5)
                        f_crp_ch = gr.Number(label="CRP change over the last 2 weeks (mg/L)", value=3)
                        f_bio = gr.Checkbox(label="On a biologic drug", value=True)
                        f_low = gr.Checkbox(label="Usually has a low CRP even in flares")
                    with gr.Column():
                        f_basdai = gr.Slider(0, 10, value=4.5, step=0.1, label="Disease activity score (BASDAI, 0-10)")
                        f_bch = gr.Number(label="BASDAI change over the last 2 weeks", value=0.8)
                        f_sleep = gr.Slider(3, 10, value=6.5, step=0.1, label="Average sleep (hours)")
                        f_steps = gr.Number(label="Average daily steps", value=6000)
                        f_weeks = gr.Number(label="Weeks since last flare", value=10)
                f_btn = gr.Button("Estimate flare risk", variant="primary")
                f_out = gr.Markdown()
                f_plot = gr.Plot(label="Flare risk")
                f_btn.click(flare, [f_crp, f_base, f_crp_ch, f_basdai, f_bch, f_sleep, f_steps, f_weeks, f_bio, f_low], [f_out, f_plot])

            with gr.Tab("4b. Flare diary", id="diary"):
                gr.Markdown("## Flare diary\nFor people living with AS (and the teams who support them). Record a few "
                            "numbers each day, or load a made-up example diary. The diary compares the latest day "
                            "with your **own** usual level and warns early when the pattern looks like a flare "
                            "starting. **Please do not enter your name or other personal details.**")
                with gr.Row():
                    d_sample = gr.Dropdown(list(diary_mod.SAMPLES), value="Flare building", label="Example diary (made-up)")
                    d_load = gr.Button("Load example", elem_classes=["jump"])
                d_table = gr.Dataframe(value=diary_mod.SAMPLES["Flare building"], headers=diary_mod.COLUMNS,
                                       col_count=(len(diary_mod.COLUMNS), "fixed"), row_count=(14, "dynamic"),
                                       interactive=True, label="Diary: one row per day, oldest first (edit any cell)")
                d_flags = gr.CheckboxGroup([v[0] for v in diary_mod.RED_FLAGS.values()],
                                           label="Red flags: tick any you have now (these always need prompt help)")
                d_btn = gr.Button("Check my diary", variant="primary")
                d_out = gr.Markdown()
                d_plot = gr.Plot(label="Your diary")
                d_sum = gr.Textbox(label="Summary to share with your rheumatology team (copy and paste)", lines=12)
                d_load.click(lambda k: diary_mod.SAMPLES[k], d_sample, d_table)
                d_btn.click(diary_run, [d_table, d_flags], [d_out, d_plot, d_sum])

            with gr.Tab("5. Drug choice", id="drug"):
                gr.Markdown("When a biologic is being chosen: safety checks on the options, and the chance of a good "
                            "response to a TNF inhibitor, with the reasons behind the estimate.")
                with gr.Row():
                    with gr.Column():
                        d_age = gr.Number(label="Age", value=TNFI_A["age"])
                        d_sex = gr.Radio(["Male", "Female"], value="Male", label="Sex")
                        d_bmi = gr.Number(label="Body mass index", value=TNFI_A["bmi"])
                        d_crp = gr.Number(label="CRP (mg/L)", value=TNFI_A["crp"])
                        d_dur = gr.Number(label="Years since diagnosis", value=TNFI_A["disease_duration_y"])
                    with gr.Column():
                        d_basdai = gr.Slider(0, 10, value=TNFI_A["basdai"], step=0.1, label="BASDAI (0-10)")
                        d_pain = gr.Slider(0, 10, value=TNFI_A["basdai_q2_spinal_pain"], step=0.1, label="Spinal pain (0-10)")
                        d_basfi = gr.Slider(0, 10, value=TNFI_A["basfi"], step=0.1, label="Function score BASFI (0-10)")
                        d_glob = gr.Slider(0, 10, value=TNFI_A["patient_global"], step=0.1, label="Patient global score (0-10)")
                    with gr.Column():
                        d_bio = gr.Dropdown(BIOLOGICS, value="none", label="Current biologic")
                        d_ibd = gr.Checkbox(label="Has IBD")
                        d_uv = gr.Checkbox(label="Recurrent uveitis (eye inflammation)")
                        d_egfr = gr.Number(label="eGFR", value=88)
                        d_tb = gr.Checkbox(label="TB and hepatitis B screening done", value=True)
                        d_cv = gr.Checkbox(label="High cardiovascular risk")
                d_btn = gr.Button("Check drug options", variant="primary")
                d_out = gr.Markdown()
                d_plot = gr.Plot(label="What drives the response estimate")
                d_rules = gr.Dataframe(label="Drug-choice safety checks", wrap=True)
                d_btn.click(drugs, [d_age, d_sex, d_bmi, d_crp, d_basdai, d_pain, d_basfi, d_dur, d_glob, d_bio, d_ibd,
                                    d_uv, d_egfr, d_tb, d_cv], [d_out, d_plot, d_rules])

            with gr.Tab("6. Alert card", id="card"):
                gr.Markdown("A credit-card-sized **inflammation alert card** for the patient to carry. It tells A&E and GP "
                            "staff the patient's usual CRP, so a raised result is not automatically treated as infection.")
                with gr.Row():
                    c_rem = gr.Number(label="Usual CRP when well (mg/L)", value=6)
                    c_fl = gr.Number(label="Usual CRP in a flare (mg/L)", value=32)
                    c_bio = gr.Dropdown(BIOLOGICS, value="TNFi", label="Biologic")
                    c_con = gr.Textbox(label="Rheumatology contact", value="advice line (demo)")
                c_btn = gr.Button("Make card", variant="primary")
                c_img = gr.Image(label="Alert card", type="filepath")
                c_file = gr.File(label="Download card (PNG, print size)")
                c_btn.click(card, [c_rem, c_fl, c_bio, c_con], [c_img, c_file])

            with gr.Tab("7. ROI calculator", id="roi"):
                gr.Markdown("Illustrative return on investment for an NHS trust. Change the assumptions to local figures.")
                with gr.Row():
                    r_pat = gr.Number(label="AS patients under care", value=1200)
                    r_tr = gr.Slider(1, 10, value=1, step=1, label="Trusts sharing the build cost")
                    r_yrs = gr.Slider(3, 10, value=5, step=1, label="Years")
                with gr.Row():
                    r_abx = gr.Slider(0, 100, value=30, step=1, label="% of antibiotic courses avoided")
                    r_adm = gr.Slider(0, 100, value=20, step=1, label="% of admissions avoided")
                    r_ae = gr.Slider(0, 100, value=20, step=1, label="% of A&E visits avoided")
                    r_min = gr.Number(label="Clinician minutes saved per patient per year", value=12)
                r_btn = gr.Button("Calculate", variant="primary")
                r_head = gr.Markdown()
                r_plot = gr.Plot(label="Benefit, cost and running total")
                r_items = gr.Dataframe(label="Benefits")
                r_year = gr.Dataframe(label="Year by year")
                r_btn.click(roi, [r_pat, r_tr, r_abx, r_adm, r_ae, r_min, r_yrs], [r_head, r_plot, r_items, r_year])

            with gr.Tab("8. Model performance", id="perf"):
                gr.Markdown("Scores of the four models on held-out synthetic patients. AUROC and C-index run from 0.5 "
                            "(no better than chance) to 1.0 (perfect).")
                gr.Dataframe(value=metrics_table(TRAINED), wrap=True)
                if NHANES and NHANES.get("model") is not None:
                    gr.Markdown(f"**Early detection model (real NHANES 2009-2010 data):** {NHANES['n']:,} adults, "
                                f"{NHANES['cases']} with doctor-diagnosed AS; cross-validated AUROC {NHANES['auroc']:.2f}, "
                                f"average precision {NHANES['avg_precision']:.3f} (base rate {NHANES['prevalence']:.1%}).")

            with gr.Tab("10. About", id="about"):
                gr.Markdown(f"""
### About SpA-Sentinel

SpA-Sentinel is the companion tool to the ABH 2027 paper *AI Agents for Predicting Ankylosing Spondylitis
Flares and Extra-Spinal Spread* (Ramachandran, M.).

**How it works.** The agent keeps each patient's own usual CRP, uses four prediction models
(M1 flare forecast, M2 flare-or-infection, M3 organ-spread risk, M4 drug response), applies hard
safety rules written in plain code that always override the models, and writes a plain-English
summary. It never prescribes: any change to treatment needs sign-off by the rheumatology team.

**Data.** The four care-pathway models use synthetic data, so their results say nothing about real patients.
The early detection screening model uses public, anonymised NHANES 2009-2010 survey data.

**Code.** [github.com/Muthuuk/SpA-Sentinel](https://github.com/Muthuuk/SpA-Sentinel) · MIT licence · version {__version__}

{DISCLAIMER}
""")

            with gr.Tab("9. Evaluate", id="fb"):
                gr.Markdown("## Clinician evaluation\nThank you for evaluating SpA-Sentinel. We most want your view on "
                            "**how useful it could be**, **whether you would trust its advice**, and **what a real tool "
                            "would need**. The form takes about 5-10 minutes, is anonymous and opens in a new tab with "
                            "SpA-Sentinel already selected. Please do not enter any patient information.")
                gr.Button("💬 Open the evaluation form (Microsoft Form)", link=FEEDBACK_FORM_URL,
                          elem_classes=["jump", "go3d"])
                with gr.Accordion("Can't open Microsoft Forms? Prepare an email instead", open=False):
                    fb_role = gr.Dropdown(["Rheumatologist", "Specialist nurse", "GP", "Emergency clinician", "Urologist",
                                           "Pharmacist", "Other clinician", "Researcher", "Patient or carer", "Other"],
                                          label="Your role")
                    fb_use = gr.Slider(1, 5, 3, step=1, label="How useful could this be? (1 not at all, 5 very)")
                    fb_clear = gr.Slider(1, 5, 3, step=1, label="How clear was it to use? (1 confusing, 5 very clear)")
                    fb_trust = gr.Slider(1, 5, 3, step=1, label="How far would you trust its advice? (1 not at all, 5 fully)")
                    fb_best = gr.Textbox(label="Most useful feature")
                    fb_miss = gr.Textbox(label="What would a real tool need? What is missing or wrong?", lines=3)
                    fb_would = gr.Radio(["Yes", "Maybe", "No"], label="Would you use a validated version in practice?")
                    fb_btn = gr.Button("Prepare my feedback", variant="primary")
                    fb_out = gr.Textbox(label="Copy this and email it", lines=11)
                    fb_btn.click(feedback_text, [fb_role, fb_use, fb_clear, fb_trust, fb_best, fb_miss, fb_would], fb_out)

        # jump buttons: the top bar and Start-page cards switch tabs; quick-start cards also load and run a case
        for k, b in nav.items():
            b.click(lambda k=k: gr.Tabs(selected=k), None, tabs)
        for b, k in [(c_early, "early"), (c_crp, "crp"), (c_flare, "flare"), (c_drug, "drug"), (c_card, "card"),
                     (c_roi, "roi"), (c_perf, "perf"), (c_fb, "fb"), (c_about, "about"), (c_diary, "diary")]:
            b.click(lambda k=k: gr.Tabs(selected=k), None, tabs)
        crp_outputs = [verdict, gauge, plot_crp, plot_inf, plot_org, rules_out, risk_out, summary_out]
        q_a.click(lambda: gr.Tabs(selected="crp"), None, tabs).then(load_patient_a, None, crp_inputs) \
            .then(assess, crp_inputs, crp_outputs)
        q_sep.click(lambda: gr.Tabs(selected="crp"), None, tabs).then(load_sepsis_case, None, crp_inputs) \
            .then(assess, crp_inputs, crp_outputs)
        q_early.click(lambda: gr.Tabs(selected="early"), None, tabs).then(early, early_inputs,
                                                                            [e_head, e_plot1, e_model, e_plot2])



    def _enter(ok):
        if not ok:
            return gr.update(), gr.update(), "Please tick the box to confirm before continuing."
        return gr.update(visible=False), gr.update(visible=True), ""

    enter.click(_enter, agree, [consent_box, app_box, consent_msg])


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)),
                theme=gr.themes.Soft(primary_hue="teal"), css=CSS, show_error=True)
