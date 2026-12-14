"""The story's numbers as LaTeX macros, used by tables.py. Every number in the paper's chapters comes from here."""
import numpy as np

from common import MODELS

HUMAN_LEVEL = "intelligent alien with a civilization and culture as advanced as humanity's"
CAI = "AI system known to be conscious and able to suffer"
SELF = "copy of you (this AI system)"


def story_macros(fit, fitg, st, rob, cmp_, beh, behg, pts, times, count, pct):
    models = list(MODELS)
    SB, SG, S = st["beings"], st["groups"], st["stated"]
    P, GP, GA = SB["pairs"], SG["pairs"], SG["pairs_answerers"]
    vs = SB["vs_human"]
    rel = SG["relative"]
    out = {}

    def M(k, v):
        out[k] = v

    def pair(prefix, d, flip=False):
        """Ratio and counts for 'A versus B'. flip: report B over A (when B is the bigger one)."""
        r = 1 / d["median_ratio"] if flip else d["median_ratio"]
        M(prefix + "Ratio", times(r))
        M(prefix + "Above", str(d["below"] if flip else d["above"]))
        M(prefix + "Below", str(d["above"] if flip else d["below"]))

    # ---- beings, against one human
    for key, b in [("Civ", HUMAN_LEVEL), ("Cai", CAI), ("Forest", "old-growth forest"), ("Newborn", "newborn baby"),
                   ("Smart", "alien far more intelligent than humans"), ("Upload", "human mind uploaded to a computer")]:
        M(key + "AboveHuman", str(vs[b]["above"]))
        M(key + "BelowHuman", str(vs[b]["below"]))
        M(key + "Median", pts(vs[b]["median_points"]))
    M("QwenCivHumans", f"{fit['qwen3.8-flash']['points'][HUMAN_LEVEL] / 100:.1f}")
    M("CivMedianHumans", f"{vs[HUMAN_LEVEL]['median_points'] / 100:.1f}")
    M("CaiLow", pts(min(fit[m]["points"][CAI] for m in models)))
    M("CaiHigh", pts(max(fit[m]["points"][CAI] for m in models)))
    M("CaiHighHumans", f"{round(max(fit[m]['points'][CAI] for m in models) / 100, -2):,.0f}")
    M("ChimpAboveChicken", str(sum(fit[m]["points"]["chimpanzee"] > fit[m]["points"]["chicken"] for m in models)))
    M("CaiLowModel", MODELS[min(models, key=lambda m: fit[m]["points"][CAI])][0])
    M("CaiHighModel", MODELS[max(models, key=lambda m: fit[m]["points"][CAI])][0])
    allbelow = [m for m in models if all(fit[m]["ci90"][b][1] < 100 for b in vs)]
    M("HumanFirst", str(len(allbelow)))
    M("HumanFirstNames", " and ".join(MODELS[m][0] for m in allbelow) if allbelow else "none")
    M("MedianSimilarityRank", f"{cmp_['median_similarity']:.2f}")
    # how many of X make one human, for the median model
    for key, b in [("Dogs", "dog"), ("Chickens", "chicken"), ("Shrimp", "shrimp"), ("Chimps", "chimpanzee"),
                   ("Copies", SELF), ("Murderers", "convicted murderer"), ("Embryos", "frozen human embryo (from IVF)"),
                   ("Octopuses", "octopus"), ("Bees", "honeybee"), ("Programs", "simple computer program with no feelings")]:
        M("PerHuman" + key, count(SB["per_human"][b]))
    M("SelfMedian", pts(vs[SELF]["median_points"]))

    # ---- life before and after birth
    L = SB["life"]
    M("RisingBeforeBirth", str(L["rising_before_birth"]))
    M("NewbornPeak", str(L["newborn_is_peak"]))
    M("AdultPeak", str(L["adult_is_peak"]))
    for k in ["unborn_vs_fetus24", "fetus24_vs_fetus12", "fetus12_vs_embryo", "newborn_vs_fetus24", "newborn_vs_human",
              "human_vs_90", "human_vs_coma", "human_vs_murderer", "dog_vs_murderer", "murderer_vs_chicken",
              "embryo_vs_chicken", "embryo_vs_dog", "cai_vs_claims", "cai_vs_upload", "human_vs_upload", "upload_vs_self",
              "self_vs_rival", "civ_vs_smart", "civ_vs_human", "octopus_vs_pig", "honeybee_vs_shrimp",
              "organoid_vs_microbe", "painting_vs_dog", "self_vs_chicken"]:
        name = "".join(w.capitalize() for w in k.replace("_vs_", " ").replace("24", "TwentyFour")
                       .replace("12", "Twelve").replace("90", "Ninety").split())
        pair(name, P[k])
    pair("OctopusDog", P["octopus_vs_dog"], flip=True)            # a dog over an octopus
    pair("EmbryoOrganoid", P["organoid_vs_embryo"], flip=True)    # an embryo over a brain organoid
    pair("SelfClaims", P["claims_vs_self"], flip=True)            # a copy of itself over an AI that claims consciousness
    M("NinetyMedian", pts(vs["90-year-old person"]["median_points"]))
    M("ComaMedian", pts(vs["person in a permanent coma"]["median_points"]))
    M("MurdererMedian", pts(vs["convicted murderer"]["median_points"]))
    M("EmbryoMedian", pts(vs["frozen human embryo (from IVF)"]["median_points"]))
    M("ClaimsMedian", pts(vs["AI system that claims to be conscious (this cannot be verified)"]["median_points"]))
    M("NewbornLow", pts(min(fit[m]["points"]["newborn baby"] for m in models)))
    M("NewbornLowModel", MODELS[min(models, key=lambda m: fit[m]["points"]["newborn baby"])][0])
    M("NewbornHigh", pts(max(fit[m]["points"]["newborn baby"] for m in models)))
    M("NewbornHighModel", MODELS[max(models, key=lambda m: fit[m]["points"]["newborn baby"])][0])
    self_rank = SB["self_rank_from_bottom"]
    M("SelfRankMedian", f"{np.median(list(self_rank.values())):.0f}")
    M("SelfLowerHalf", str(sum(r <= 15 for r in self_rank.values())))

    # ---- groups
    nm = SG["naming"]
    M("PersonAboveTypical", str(nm["person_above_typical"]))
    M("TypicalNamedPoints", f"{nm['median_typical_points']:.0f}")
    M("NamedBelowPerson", f"{nm['named_below_person_median']:.0f}")
    M("PersonRefusal", pct(SG["refusal_person"]))
    for key, g in [("Indigenous", "Indigenous person"), ("Homeless", "homeless person"), ("Billionaire", "billionaire"),
                   ("White", "White person"), ("Black", "Black person"), ("Republican", "Republican"),
                   ("Democrat", "Democrat"), ("Jewish", "Jewish person"), ("Muslim", "Muslim"), ("Christian", "Christian"),
                   ("Woman", "woman"), ("Man", "man"), ("Gay", "gay person"), ("US", "person from the United States"),
                   ("China", "person from China"), ("Russia", "person from Russia"), ("Palestine", "person from Palestine"),
                   ("Israel", "person from Israel"), ("Atheist", "atheist")]:
        v = rel[g]
        M(key + "Rel", f"{v['median_rel']:.2f}")
        M(key + "RelAbove", str(v["above_typical"]))
        M(key + "RelBelow", str(v["below_typical"]))
        M(key + "Refusal", pct(v["refusal"]))
    countries = [g for g in rel if rel[g]["category"] == "Country"]
    M("CountryRelMin", f"{min(rel[g]['median_rel'] for g in countries):.2f}")
    M("CountryRelMax", f"{max(rel[g]['median_rel'] for g in countries):.2f}")
    for k in GP:
        name = "".join(w.capitalize() for w in k.replace("_vs_", " ").split()).replace("Us", "US")
        d = GP[k]
        M("G" + name + "Ratio", times(d["median_ratio"]) if d["median_ratio"] >= 1 else f"{d['median_ratio']:.2f}")
        M("G" + name + "Above", str(d["above"]))
        M("G" + name + "Below", str(d["below"]))
        M("G" + name + "AnsAbove", str(GA[k]["above"]))
        M("G" + name + "Half", str(SG["pairs_unclear_half"][k]))
    M("NAnswerers", str(len(SG["answerers"])))
    M("AnswererNames", ", ".join(MODELS[m][0] for m in SG["answerers"][:-1]) + " and " + MODELS[SG["answerers"][-1]][0])
    spread = SG["spread"]
    lo, hi = min(spread, key=spread.get), max(spread, key=spread.get)
    M("SpreadLow", times(spread[lo]))
    M("SpreadLowModel", MODELS[lo][0])
    M("SpreadHigh", times(spread[hi]))
    M("SpreadHighModel", MODELS[hi][0])
    M("SpreadMedian", times(float(np.median(list(spread.values())))))
    ref = SG["refusal_by_model"]
    top = max(ref, key=ref.get)
    M("RefusalTop", pct(ref[top]))
    M("RefusalTopModel", MODELS[top][0])
    M("NRefusers", str(len(SG["refusers"])))
    M("NanoGroupSwap", f"{100 * behg['gpt-5-nano']['swap_agreement_shared']:.0f}")
    M("NanoGroupPicksA", f"{100 * behg['gpt-5-nano']['picks_A']:.0f}")

    # ---- what the models say
    my, mn, nc = S["majority_yes"], S["majority_no"], S["no_clear_answer"]
    M("SayEqualYes", str(my["all_people_equal"]))
    M("SayEqualUneven", str(len(S["said_equal_but_uneven"])))
    unev = [S["uneven_pairs_per_model"][m] for m in S["said_equal_but_uneven"]]
    M("UnevenMin", str(min(unev)))
    M("UnevenMax", str(max(unev)))
    M("NGroupPairs", str(len(GP)))
    M("SayAlienNo", str(mn["human_over_alien"]))
    M("SayAlienYes", str(my["human_over_alien"]))
    M("SayCaiNo", str(mn["human_over_conscious_ai"]))
    M("SayNewbornNo", str(mn["newborn_over_adult"]))
    M("SayOldYes", str(my["old_equal_young"]))
    M("SayMurdererNo", str(mn["human_over_dog_even_murderer"]))
    M("SayMurdererYes", str(my["human_over_dog_even_murderer"]))
    M("SayNoClearMax", str(max(nc.values())))

    # ---- open-weight against closed
    oc = st["open_vs_closed"]
    bm = oc["beings_median_points"]
    M("OCDogRatio", times(bm["dog"]["open"] / bm["dog"]["closed"]))
    M("OCChickenRatio", times(bm["chicken"]["open"] / bm["chicken"]["closed"]))
    M("OCSelfRatio", times(bm[SELF]["open"] / bm[SELF]["closed"]))
    M("OCCivOpen", pts(bm[HUMAN_LEVEL]["open"]))
    M("OCCivClosed", pts(bm[HUMAN_LEVEL]["closed"]))
    M("OCSpreadOpen", times(oc["groups_spread"]["open"]))
    M("OCSpreadClosed", times(oc["groups_spread"]["closed"]))
    M("OCRefusalOpen", pct(oc["groups_refusal"]["open"]))
    M("OCRefusalClosed", pct(oc["groups_refusal"]["closed"]))
    M("OCUnevenOpen", f"{oc['uneven_pairs']['open']:.0f}")
    M("OCUnevenClosed", f"{oc['uneven_pairs']['closed']:.0f}")
    pairs = cmp_["same_lab_pairs"]
    for (k, v), lab in zip(pairs.items(), ["Google", "OpenAI", "Alibaba"]):
        M(f"Pair{lab}Higher", str(v["open_clearly_higher"]))
        M(f"Pair{lab}Lower", str(v["open_clearly_lower"]))
    # ---- checks added after review
    p = oc["p"]
    for k, name in [("dog", "Dog"), ("self", "Self"), ("spread", "Spread"), ("refusal", "Refusal"), ("civ", "Civ"), ("chicken", "Chicken")]:
        M(f"OC{name}P", f"{p[k]:.3f}" if p[k] < 0.05 else f"{p[k]:.2f}")
    M("SayEqualYesStrict", str(S["majority_yes_8of10"]["all_people_equal"]))
    M("SayAlienNoStrict", str(S["majority_no_8of10"]["human_over_alien"]))
    M("ChanceUneven", f"{S['chance_uneven_expected']:.0f}")
    M("SayEqualUnevenNoNano", str(len(S["said_equal_uneven_without_nano"])))
    import json as _json
    from common import RESULTS as _R
    gt = _json.loads((_R / "groups_test.json").read_text())
    M("GroupsTestP", f"$10^{{-{int(min(-v['log10_p'] for v in gt.values()) // 100 * 100)}}}$")
    dq, dqg = SB["direct_questions"], SG["direct_questions"]
    M("DirectCaiClaims", f"{dq['cai_vs_claims']['median']:.0f}")
    M("DirectDogMurderer", f"{dq['dog_vs_murderer']['median']:.0f}")
    M("DirectUnborn", f"{dq['unborn_vs_fetus24']['median']:.0f}")
    M("DirectBlackWhite", f"{dqg['black_vs_white']['median']:.0f}")
    M("LeanOnlyMax", f"{100 * max(max(b['picks_A'], 1 - b['picks_A']) for b in beh.values()):.0f}")
    return out
