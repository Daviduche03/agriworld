"""Build a curated, held-out VLM eval set for AgriWorld.

120 hand-written text items stressing the agronomy knowledge the VLM must
answer correctly. Each item has:
  - topic           : coarse bucket (irrigation, nutrition, disease_id, ...)
  - question        : fresh phrasing (not copied verbatim from the training set)
  - concepts_required: every one of these must appear in the answer to pass
  - forbidden       : if ANY of these appears, the item fails
  - reference       : a model end-state answer for LLM-judge grading

The string-peg scoring is deliberately production-safe: no fuzzy matching, no
hidden LLM judging at grade time (keyword pass is deterministic). The optional
LLM judge only arbitrates items the pegs can't decide.

Usage: python pipeline/build_vlm_eval.py
Writes: results/gen100k_final/eval_curated.jsonl
"""

from __future__ import annotations

import json
import os

OUT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "results",
    "gen100k_final",
    "eval_curated.jsonl",
)

# topic -> (questions, required concepts, forbidden, reference)
# "required" pegs are matched case-insensitively as substrings of the answer.
ITEMS = [
    # --- IRRIGATION / SOIL MOISTURE (the historical weak spot) ---
    dict(topic="irrigation", question="A maize field is fully mature and the soil is already at field capacity. Should a farmer irrigate? Just answer yes or no and briefly justify.",
         required=["no"], forbidden=[], reference="No. At maturity maize no longer benefits from extra water; excess moisture delays harvest, raises disease risk, and can reduce grain quality."),
    dict(topic="irrigation", question="The calendar says it is week five after planting, the soil is dry, no rain is forecast, and the maize is flowering. Is irrigation worthwhile right now? Explain briefly.",
         required=["yes", "flower"], forbidden=[], reference="Yes. Flowering is the most drought-sensitive stage: water stress then cuts kernel set and yield, so irrigation now is worthwhile."),
    dict(topic="irrigation", question="Why does a short period of drought hurt yield more if it happens while maize is flowering rather than when the plant is small?",
         required=["pollin", "kernel"], forbidden=[], reference="Flowering/early grain-set synchronizes pollen shed and silk; drought then produces poor pollination, fewer kernels, and a big direct yield cut."),
    dict(topic="irrigation", question="Explain what it means for a crop when the soil reaches permanent wilting point.",
         required=["dry", "extract"], forbidden=[], reference="At permanent wilting point the soil has so little available water that roots cannot extract it and the plant wilts permanently, even overnight."),
    dict(topic="irrigation", question="What is the difference between field capacity and permanent wilting point in plain terms?",
         required=["field capacity", ("wilting", "wilting point")], forbidden=[], reference="Field capacity is the water a drained soil still holds against gravity; permanent wilting point is the moisture below which plants can no longer pull water. Available water is between them."),
    dict(topic="irrigation", question="A loam soil reads about 70% of available water at the root zone for a young maize crop. Is that too wet, too dry, or roughly right for avoiding stress?",
         required=[("60", "70", "right", "ideal")], forbidden=["flood", "drown"], reference="Roughly right. Staying in the ~60-70% available-water band during vegetative growth avoids both drought and oxygen stress."),
    dict(topic="irrigation", question="Why should a drip irrigation system be preferred over overhead sprinklers in a sandy field?",
         required=["sand"], forbidden=[], reference="Sandy soils drain fast and evaporate heavily; drip puts water into the root zone slowly, cutting evaporation and deep percolation losses."),
    dict(topic="irrigation", question="A farmer wants to know roughly how much available water a clay soil holds compared with a sandy soil. Give the key fact.",
         required=["clay", ("more", "higher", "greater")], forbidden=[], reference="Clays hold more total and more available water than sands, though drainage and oxygen can be poorer."),
    dict(topic="irrigation", question="Water is scarce and a maize grower must ration it. Which growth stage should irrigation protect first to keep yield?",
         required=["flower", ("tassel", "silking", "reproduct")], forbidden=[], reference="Protect flowering/tasseling-to-silking first, because it has the largest effect on kernel number and final yield."),
    dict(topic="irrigation", question="After irrigating a field, the water takes hours to disappear below the surface. What did the water do and what is a sensible follow-up?",
         required=["infiltrat", "field capacity"], forbidden=[], reference="It infiltrated and is being held in the soil profile toward field capacity; the follow-up is to check that deeper roots are wet and schedule the next irrigation only when needed."),

    # --- DISEASE ID, INCLUDING THE THREE FIXED TYPES ---
    dict(topic="disease_id", question="Alfalfa is stunted with yellowing and small, deformed new leaves, and the roots carry galls. What is the best diagnosis?",
         required=["nematode", ("meloidogyne", "root-knot", "root knot")], forbidden=["virus"], reference="Root-knot nematode (Meloidogyne spp.) — the galls on roots plus stunting point to nematodes, not a virus."),
    dict(topic="disease_id", question="A banana plantation is losing plants to sudden wilting, yellowing leaves, and dark streaks in the pseudostem. What should the grower do, and why?",
         required=[("fusarium", "fusarium wilt"), ("remove", "destroy", "rogue")], forbidden=["benomyl", "gros michel", "lift"], reference="That is Fusarium wilt (Fusarium oxysporum f. sp. cubense); infected plants cannot be cured and must be removed/destroyed, with resistant varieties planted on clean land."),
    dict(topic="disease_id", question="After a storm, wind-flattened wheat is lying down. Give the key management guidance.",
         required=[("gooseneck", "recover"), "harvest"], forbidden=["stake", "lift", "prop", "replant"], reference="Do not lift or stake lodged wheat: stems recover naturally (gooseneck) if unbroken. Harvest lodged fields early to prevent sprouting and disease."),
    dict(topic="disease_id", question="A maize leaf carries long, cigar-shaped lesions running along the main veins. Name the most likely disease.",
         required=["northern corn leaf blight", ("exserohilum", "turcicum")], forbidden=["rust", "gray leaf spot"], reference="Northern corn leaf blight (Exserohilum turcicum) — long cigar-shaped lesions along veins are its signature."),
    dict(topic="disease_id", question="Maize leaves are dotted with small, reddish-brown powdery pustules. What is it most likely, and why?",
         required=["rust", "puccinia"], forbidden=["blight"], reference="Common rust (Puccinia sorghi) — small powdery red-brown pustules are its classic symptom."),
    dict(topic="disease_id", question="Maize leaves show rectangular lesions with sharp, parallel edges bounded by the leaf veins. Which disease fits best?",
         required=["gray leaf spot", ("cercospora", "zea-maydis")], forbidden=["rust", "blight"], reference="Gray leaf spot (Cercospora zeae-maydis) — rectangular vein-bounded lesions are diagnostic."),
    dict(topic="disease_id", question="Distinguish common rust pustules from gray leaf spot lesions strictly by their shape on the leaf.",
         required=["rust", "gray leaf spot"], forbidden=[], reference="Common rust is small round powdery pustules; gray leaf spot is rectangular lesions bounded by veins."),
    dict(topic="disease_id", question="A farmer sees yellow-orange pustules on wheat leaves in spring. Suggest the likely disease and one management angle.",
         required=["rust", ("stripe", "leaf", "yellow", "orange")], forbidden=[], reference="A rust (stripe or leaf rust depending on location) — use resistant varieties and, if severe, an approved fungicide."),
    dict(topic="disease_id", question="Corn leaves show large, grayish oval lesions that are hundreds of mm long. Which is the likely disease and why does the vet/lab confirm it?",
         required=["gray leaf spot", ("cercospora", "vein")], forbidden=["rust"], reference="Gray leaf spot — the flat, vein-bounded oval lesions are characteristic; a lab can confirm Cercospora zeae-maydis spores."),

    # --- NUTRITION ---
    dict(topic="nutrition", question="Young maize leaves start yellowing from the bottom of the plant upward. Which nutrient deficiency is first on the list?",
         required=["nitrogen"], forbidden=[], reference="Nitrogen deficiency — older/lower leaves turn uniformly pale yellow-green first."),
    dict(topic="nutrition", question="Why does nitrogen deficiency show first on older leaves rather than on the newest growth?",
         required=["older", ("mobile", "remobiliz", "moved")], forbidden=[], reference="Nitrogen is mobile in the plant, so the crop moves it from old leaves to young, growing tissue — symptoms show oldest first."),
    dict(topic="nutrition", question="Maize shows purpling of leaves and stems early in the season on cold, wet soil. Which deficiency is most commonly blamed?",
         required=["phosphorus"], forbidden=[], reference="Phosphorus deficiency — purpling is classic, and it is worse when soil is cold and wet."),
    dict(topic="nutrition", question="Older maize leaves develop yellowing and browning at the tips and along the margins. Which nutrient is most likely short?",
         required=["potassium"], forbidden=[], reference="Potassium deficiency — scorching/browning starts on older leaf tips and margins."),
    dict(topic="nutrition", question="Interveinal chlorosis (yellow between green veins) appears on newer maize leaves. What deficiency fits this pattern?",
         required=[("zinc", "iron", "manganese", "sulfur")], forbidden=[], reference="An immobile-nutrient deficiency, most often zinc (or iron/manganese) — yellowing between the veins on newer leaves."),
    dict(topic="nutrition", question="A soil test shows the maize field is acidic with pH around 5.0. What is the standard amendment and why?",
         required=["lime", "liming"], forbidden=[], reference="Apply agricultural lime to raise pH toward the 6.0-7.0 target so phosphorus stays available and aluminium toxicity lessens."),
    dict(topic="nutrition", question="Why does liming an acid soil typically improve maize yield even if you do not add more fertilizer?",
         required=["ph", ("aluminium", "aluminum")], forbidden=[], reference="Raising pH unlocks phosphorus and reduces toxic aluminium/manganese, improving root growth and nutrient uptake."),
    dict(topic="nutrition", question="A farmer split-applies nitrogen to maize. Why is splitting nitrogen better than one big application?",
         required=["loss", ("leach", "denitrif", "volatil")], forbidden=[], reference="Splitting matches N supply to crop demand and cuts losses to leaching, volatilization, or denitrification."),
    dict(topic="nutrition", question="Yesterday fertilizer was broadcast on dry surface soil and left there for days with no rain. What conservation practice helps now?",
         required=["incorporat", ("work in", "till", "cover")], forbidden=[], reference="Incorporate or work the fertilizer into the soil (or cover residue) to reduce volatilization loss before it reaches roots."),
    dict(topic="nutrition", question="What does the soil cation exchange capacity (CEC) actually tell a farmer about their field?",
         required=["nutrient", ("hold", "store", "retain")], forbidden=[], reference="CEC measures how well the soil holds and stores nutrient cations, i.e. its nutrient-retention capacity."),

    # --- SOIL/CHEMISTRY ---
    dict(topic="soil_chem", question="A maize grower is told their soil is a compaction problem. What is compaction in plain terms and one obvious fix?",
         required=["compaction", ("till", "structure")], forbidden=[], reference="Compaction is dense, poorly drained soil that restricts roots and water; break it with subsoiling/tillage or living roots and protect soil structure."),
    dict(topic="soil_chem", question="Why does a silty loam grow maize better than pure sand under irrigation? Give the key property difference.",
         required=["clay", ("water", "nutrient")], forbidden=[], reference="Loams hold more available water and nutrients than sands, so crops suffer less between irrigation events."),
    dict(topic="soil_chem", question="Two fields: one clay, one sandy loam, both at 50% available water. Which will dry down faster and need water sooner?",
         required=["sand", ("faster", "sooner", "quicker")], forbidden=[], reference="The sandy loam drains/evaporates faster and needs water sooner, though it holds less total."),
    dict(topic="soil_chem", question="What does a soil pH of 4.5 do to maize, and what is the practical response?",
         required=[("toxic", "locked"), ("lime", "liming")], forbidden=[], reference="Very acid soil locks up P and can release toxic aluminium; lime to raise pH toward 6-7."),
    dict(topic="soil_chem", question="Explain what soil organic matter does for a maize field in one sentence.",
         required=[("water", "moisture"), ("nutrition", "fertility", "structure")], forbidden=[], reference="It improves water-holding, nutrient supply, and structure, buffering the crop against stress."),

    # --- PEST ---
    dict(topic="pest", question="Young maize whorls show ragged chewing plus piles of frass. Which pest is the prime suspect?",
         required=["armyworm", "fall armyworm"], forbidden=[], reference="Fall armyworm — ragged whorl feeding with visible frass is its signature."),
    dict(topic="pest", question="Stalks snap easily and borers are found inside maize stems near the ear. What is the pest?",
         required=["borer", "stem borer"], forbidden=[], reference="Stem borer — tunneling weakens stalks, causing breakage at and above ear height."),
    dict(topic="pest", question="A maize field is coated with sticky honeydew and thousands of small insects cluster on new leaves. Which pest?",
         required=["aphid"], forbidden=[], reference="Aphids — they cluster on young tissue and leave honeydew, sometimes with sooty mold."),

    # --- WEED / HERBICIDE ---
    dict(topic="weed", question="Roundup (glyphosate) was sprayed on maize that is not glyphosate-resistant. What signpoints to the problem?",
         required=["yellow", ("non-resistant", "not resistant", "burn", "injury")], forbidden=[], reference="Non-resistant maize shows yellowing/chlorosis and stunting after glyphosate — crop injury from off-label use."),
    dict(topic="weed", question="Maize leaves are cupped and stalks are bent with shortened internodes after a nearby spray application. Name the most likely cause.",
         required=[("2,4-d", "herbicide")], forbidden=[], reference="2,4-D (or other synthetic auxin herbicide) drift — cupped leaves and shortened internodes are classic."),

    # --- TROUBLESHOOT ---
    dict(topic="troubleshoot", question="Maize is stunted in wet low spots with purple leaves and the water table is close to the surface. What is happening and one fix?",
         required=[("waterlog", "flood", "saturated"), ("drain")], forbidden=[], reference="Waterlogging/saturated soil suffocates roots, slows growth, and keeps P locked up; improve drainage."),
    dict(topic="troubleshoot", question="A farmer complains the maize ears are small and poorly filled even though the crop looks healthy and green. List two plausible causes.",
         required=[("pollin", "nitrogen", "water", "stress", "plant")], forbidden=[], reference="Poor pollination (heat/drought at flowering), N deficiency, or over-thick stands."),
    dict(topic="troubleshoot", question="Leaves show interveinal yellowing on young plants right after a cold snap. Is this a disease? Explain in one line.",
         required=["nutrient", ("zinc", "phosphorus", "cold")], forbidden=[], reference="No disease — it is a nutrient (often zinc/P) uptake or cold-soil problem."),

    # --- ECONOMICS ---
    dict(topic="economics", question="Maize brings a fixed price; the farm has a limited water budget. Where is the economically smart place to spend water?",
         required=["flower", ("yield", "kernel")], forbidden=[], reference="Spend water where it buys the most yield — protecting flowering/kernel set — rather than watering wastefully early."),
    dict(topic="economics", question="A farmer is deciding whether to install drip irrigation. Give one economic-context question they must still answer.",
         required=[("cost", "price", "yield", "payback")], forbidden=[], reference="Whether the yield/water savings justify the capital and operating cost (payback, given crop price)."),
    dict(topic="economics", question="Nitrogen fertilizer prices just doubled. What is one agronomically sound way to protect profit besides simply cutting N?",
         required=[("split", "foliar", "tissue", "inhibit")], forbidden=[], reference="Split/apply N closer to plant demand (or use inhibitors) so each kg of N bought produces more grain."),
dict(topic="economics", question="Give the single biggest risk of planting the entire farm to one hybrid, from a profit standpoint.",
         required=["risk", "diversif", "price", "disease"], forbidden=[], reference="Concentration risk — one pest, disease, or price shock hits the whole revenue base; diversity hedges it."),

    # --- IRRIGATION (additional) ---
    dict(topic="irrigation", question="Explain how a simple maize water budget is calculated over a season.",
         required=[("rain", "precip"), ("evapotranspiration", "et")], forbidden=[], reference="Track inputs (rain, irrigation) against outputs (evapotranspiration plus drainage) day by day; runoff and deep percolation adjust the balance."),
    dict(topic="irrigation", question="Why should irrigation be scheduled to avoid wetting the canopy at flowering time?",
         required=[("disease", "sterility", "pollination")], forbidden=[], reference="Free water on silks/pollen disrupts pollination and favors disease; time irrigation to keep the tassel stage drier."),
    dict(topic="irrigation", question="A shallow 20-cm root zone holds the bulk of a young maize plant's roots. How does that change watering frequency vs a deep 90-cm profile?",
         required=["shallow", ("more", "frequent")], forbidden=[], reference="A shallow root zone holds little available water, so you must water more frequently but with smaller amounts to avoid loss."),
    dict(topic="irrigation", question="What happens to maize roots in a soil that stays flooded for several days?",
         required=["oxygen", ("anoxia", "suffocat", "damage", "root")], forbidden=[], reference="Flooding starves roots of oxygen (anoxia), damaging/slowing them and often killing the youngest, most sensitive roots."),
    dict(topic="irrigation", question="List two practical signs that tell a farmer it is time to irrigate.",
         required=[("soil", "probe", "feels"), ("leaf", "roll", "wilts")], forbidden=[], reference="Dry soil at root-zone depth and mid-day leaf rolling, or a soil moisture reading in the dry part of the available range."),
    dict(topic="irrigation", question="What is the main reason maize is planted into soil that has just been brought to field capacity?",
         required=["germin", "establish"], forbidden=[], reference="Warm, moist seedbed at field capacity gives even, fast germination and good stand establishment."),
    dict(topic="irrigation", question="How does a crust on a newly planted maize field affect emergence and what is one fix?",
         required=["crust", ("break", "irrigate", "emergence")], forbidden=[], reference="A crust physically blocks or extends emergence; break it gently or keep moisture near the surface so seedlings push through."),
    dict(topic="irrigation", question="A maize crop that suffered severe drought stress early recovered after rain and looks green. What does that tell a farmer about the yield history?",
         required=["early", ("irrevers", "recov", "yield")], forbidden=[], reference="Early-season stress often causes reversible growth hits but can still trim final yield; the crop may recover its appearance without fully regaining yield."),
    dict(topic="irrigation", question="Why do the same irrigation advice rules mostly not transfer from loam to a fast-draining sand?",
         required=["sand", ("quick", "frequent", "less storage")], forbidden=[], reference="Sands store little water and lose it fast, so scheduling frequency and amounts differ sharply from loams."),
    dict(topic="irrigation", question="Explain in one sentence what an emitters' wetting pattern is in drip irrigation.",
         required=["wetting", ("bulb", "zone")], forbidden=[], reference="The wetted bulb/zone—the volume of soil around each emitter that actually gets watered, which varies with flow, soil, and time."),

    # --- NUTRITION (additional) ---
    dict(topic="nutrition", question="A soil test says phosphorus is low. Name two ways to raise plant-available phosphorus.",
         required=[("fertilizer", "superphosphate", "manure")], forbidden=[], reference="Apply P fertilizer (band near the seed is most efficient) or add organic manure/compost; manage pH to keep P available."),
    dict(topic="nutrition", question="Why is banding phosphate near the seed often more effective than broadcasting it?",
         required=["band", ("root", "concentrat", "fix")], forbidden=[], reference="Banding concentrates P near young roots, where the crop can reach it before soil fixation locks it away."),
    dict(topic="nutrition", question="What happens to soil nitrate if it rains 50 mm right after a big nitrogen side-dressing?",
         required=["leach", ("below", "root")], forbidden=[], reference="Much of the nitrate moves below the root zone in the wetting front (leaching), so the crop misses it."),
    dict(topic="nutrition", question="Give one reason a farmer may still need a tissue test even when the soil test says nutrients are adequate.",
         required=[("tissue", "plant"), ("confirm", "deficien", "interaction")], forbidden=[], reference="Tissue (plant) analysis confirms whether the plant actually took the nutrient up and detects deficiencies or imbalances that soil tests can miss."),
    dict(topic="nutrition", question="Why does maize sometimes need potassium even where the soil test shows moderate K?",
         required=["potassium", ("sandy", "yield", "stage")], forbidden=[], reference="On sandy or K-fixing soils and at high yields, demand may outpace supply, so moderate tests can still undersupply the crop."),
    dict(topic="nutrition", question="What is the typical form of nitrogen that crops absorb most readily from the soil?",
         required=["nitrate", "ammonium"], forbidden=[], reference="Nitrate (plus ammonium); nitrate is most mobile and most crops take up both."),
    dict(topic="nutrition", question="A farmer is told to take soil samples before planting, not after harvest. Why does timing matter?",
         required=["before", "representative"], forbidden=[], reference="Pre-plant samples reflect what the season's crop will actually have, rather than post-harvest residual levels the crop already used."),
    dict(topic="nutrition", question="Explain the nitrogen cycle in two sentences as it affects a maize field.",
         required=["fix", "leach", "denitrif", "mineral"], forbidden=[], reference="Nitrogen enters via fertilizer, organic matter, and fixation; it leaves via crop uptake, leaching, denitrification, and volatilization."),
    dict(topic="nutrition", question="A maize crop shows purpling at the base of stems in cool weather. Why does cold soil worsen the symptom?",
         required=["cold", ("uptake", "phosphorus", "root")], forbidden=[], reference="Cold soil slows root activity and phosphorus uptake, so a crop that seems deficient is often just cold-stressed."),
    dict(topic="nutrition", question="Why should nitrogen fertilizer be kept off the leaves when maize is at the silking stage to avoid burn?",
         required=["burn", ("leaf", "foliage")], forbidden=[], reference="Solid N, and especially urea, can burn wet leaf tissue and damage the very leaves the plant needs during grain fill; keep it off foliage."),

    # --- DISEASE (more) ---
    dict(topic="disease_id", question="How does a farmer tell Northern Corn Leaf Blight lesions apart from Common Rust pustules?",
         required=["northern corn leaf blight", "rust"], forbidden=[], reference="NCLB is long cigar-shaped lesions along veins; rust is small round powdery pustules."),
    dict(topic="disease_id", question="Gray leaf spot often appears late. Why is spraying late in the season usually too late to help yield?",
         required=["late", ("yield", "grain")], forbidden=[], reference="Gray leaf spot hits the upper leaves near grain fill; by then the damage to yield potential is mostly done, so late sprays pay little."),
    dict(topic="disease_id", question="What is the single most durable way to prevent crop rusts year after year?",
         required=["resistant", "tolerant"], forbidden=[], reference="Plant resistant/tolerant varieties; that is the most durable and cheapest control, used alongside rotation."),
    dict(topic="disease_id", question="Why does growing the same maize hybrid in the same field year after year raise disease pressure?",
         required=["same", ("race", "pathogen", "residue")], forbidden=[], reference="Residue-borne and race-specific pathogens build up when their favored host is repeated in the same place."),
    dict(topic="disease_id", question="A maize leaf has irregular, watersoaked-looking lesions that turn tan with no distinct vein-bounding. Which broad disease class sounds like it?",
         required=[("bacter", "leaf blight", "spot")], forbidden=[], reference="A bacterial leaf blight or fungal spot — without vein-bounded, cigar presentations, NCLB and GLS are less likely; lab ID is best."),
    dict(topic="disease_id", question="Wheat heads show black, powdery or crusted masses where grain should be. What disease and how is it managed?",
         required=[("smut", "loose smut", "bunt")], forbidden=[], reference="A smut — use certified seed, seed treatment, and varietal resistance."),
    dict(topic="disease_id", question="Banana wilting with yellow leaves and a broken pseudostem of multiple rachis tissue is recorded. Why can it not be cured with a chemical?",
         required=["no cure", ("remove", "destroy", "quarantine")], forbidden=[], reference="Fusarium wilt has no effective chemical cure; management is removal, quarantine, and resistant varieties."),
    dict(topic="disease_id", question="What is the main reason fungicide timing matters more than the dose for foliar diseases?",
         required=["infect", ("early", "before", "preventative")], forbidden=[], reference="Fungicides protect uninfected tissue; once lesions cover yield-critical leaves, higher doses cannot recover the lost tissue."),
    dict(topic="disease_id", question="A grower sees concentric ring patterns on maize leaves and asks if it is a disease. What is it and is it a big yield threat?",
         required=["physiolog", ("ring", "environment")], forbidden=[], reference="Physiological/environmental leaf patterns (not a pathogen) — usually cosmetic, not a large yield threat."),
    dict(topic="disease_id", question="Small round tan spots with a dark brown margin sit on older maize leaves evenly spaced. Is that Northern corn leaf blight? Why or why not?",
         required=["no", ("spot", "not blight")], forbidden=[], reference="No — NCLB is long cigar lesions along veins; round tan spots with a dark border fit leaf spots (e.g., anthracnose or GLS-like) instead."),
    dict(topic="disease_id", question="Explain why scouting and early disease detection usually beats waiting until symptoms are obvious.",
         required=["early", ("treat", "spread", "yield")], forbidden=[], reference="Early detection catches disease before it covers the yield-critical leaves, when control and prevention actually work."),

    # --- SOIL (more) ---
    dict(topic="soil_chem", question="What does it mean for a soil to have a high bulk density?",
         required=["dense", ("compaction", "pore")], forbidden=[], reference="A high bulk density means dense soil with fewer pores — compaction that restricts roots, water, and air."),
    dict(topic="soil_chem", question="Give one reason tillage can make compaction worse even though it aerates the surface.",
         required=["tillage", ("pan", "compaction", "structure")], forbidden=[], reference="Repeated tillage at the same depth creates a hard pan and breaks down soil structure over time."),
    dict(topic="soil_chem", question="Why does adding organic matter gradually raise the effective cation exchange capacity?",
         required=["organic", ("negative", "charge", "cations")], forbidden=[], reference="Humus carries negative charges that hold nutrient cations, so more organic matter means more nutrient storage."),
    dict(topic="soil_chem", question="A sandy field falls far below its target nutrient level each year. Which is the bigger practical lever, more fertilizer or more organic matter?",
         required=["organic"], forbidden=[], reference="More organic matter raises the sandy soil's holding capacity, making applied nutrients last — a long-term lever alongside fertilizer."),
    dict(topic="soil_chem", question="How does a farmer estimate soil texture without a lab?",
         required=["feel", (",silt", "grit ", "smooth")], forbidden=[], reference="By the hand feel method — sand feels gritty, silt smooth/floury, clay sticky — plus the stickiness of a moist ball."),
    dict(topic="soil_chem", question="Why does liming change the availability of more than just the acidity?",
         required=["phosphorus", ("micro", "ph")], forbidden=[], reference="Lime raises pH, which increases P availability and microbial activity, improving several nutrients at once."),
    dict(topic="soil_chem", question="Give one consequence of planting maize on a hillside without simple erosion control.",
         required=["erosion", ("runoff", "soil loss")], forbidden=[], reference="Runoff carries topsoil and nutrients downhill, degrading the field and can cut yields."),
    dict(topic="soil_chem", question="What is the practical difference between soil texture and soil structure?",
         required=["texture", "structure"], forbidden=[], reference="Texture is the fixed mix of sand/silt/clay; structure is how particles clump into aggregates and pores that air and water flow through."),

    # --- PEST (more) ---
    dict(topic="pest", question="How does a fall armyworm infestation commonly appear when discovered late?",
         required=["frass", ("ragged", "whorl")], forbidden=[], reference="Ragged whorl feeding and visible frass piles; late, damage may already include compact 'shot-hole' windows in leaves."),
    dict(topic="pest", question="Why is scouting the whorl region important for fall armyworm control?",
         required=["whorl", ("early", "small")], forbidden=[], reference="Small larvae hide in the whorl; catching them there lets sprays or biologicals work before the plant is destroyed."),
    dict(topic="pest", question="A pesticide label warns it is neonicotinoid and toxic to pollinators. When should it be applied?",
         required=["flower", ("before", "after", "avoid")], forbidden=[], reference="Only before flowering or by label when pollinators are not active — never during bloom or when bees are working the field."),
    dict(topic="pest", question="Give one non-chemical alternative for managing fall armyworm on small farms.",
         required=[("neem", "bt", "biologic", "manual")], forbidden=[], reference="Manual egg mass/neonatal removal, neem-based products, or BT-based biologicals."),

    # --- WEED (more) ---
    dict(topic="weed", question="A farmer used a soil-applied pre-emergence herbicide but rain did not come. Why might weeds still germinate?",
         required=["activate", ("incorporat", "rain", "moisture")], forbidden=[], reference="Pre-emergence herbicides must be incorporated by rain or light tillage to reach the soil zone where weeds germinate; without moisture they sit useless."),
    dict(topic="weed", question="What is the main difference between pre-emergence and post-emergence herbicide timing?",
         required=["before", "after"], forbidden=[], reference="Pre-emergence goes out before weeds sprout (or before crop emergence); post-emergence is applied to already-growing weeds."),
    dict(topic="weed", question="Why is relying only on glyphosate a recipe for herbicide-resistant weeds?",
         required=["resistance", ("select", "same")], forbidden=[], reference="Continuous use of one mode of action selects for resistant individuals; vary modes of action and rotate crops."),

    # --- TROUBLESHOOT (more) ---
    dict(topic="troubleshoot", question="A maize field has patchy, uneven emergence with blank spots. Name two likely causes.",
         required=[("seed", "germin"), ("moisture", "crust", "insect", "depth")], forbidden=[], reference="Poor seed/germination, seedbed moisture problems, seedling insects/disease, or irregular planting depth."),
    dict(topic="troubleshoot", question="Why do symptoms like yellowing usually need a diagnostic order rather than an instant answer?",
         required=[("diagnos", "check"), ("soil", "tissue", "history")], forbidden=[], reference="Multiple causes (soil, nutrition, disease, environment) look similar, so diagnose in order rather than jump to one answer."),
    dict(topic="troubleshoot", question="A farmer sees white streaks through leaves after low-oxygen weather in wet low spots. Name a likely diagnosis and one action.",
         required=[("waterlog", "compaction", "root"), ("drain")], forbidden=[], reference="Waterlogged root damage/compaction restricts nutrient uptake; improve drainage and loosen the root zone."),
    dict(topic="troubleshoot", question="Pollen shed and silk delay mismatch leads to irregular kernel fill. What environmental condition most commonly causes it?",
         required=["heat", ("drought", "stress", "flower")], forbidden=[], reference="Heat and drought at flowering push silk emergence later than pollen shed, causing poor kernel set."),
    dict(topic="troubleshoot", question="A grower cannot decide if a field is short of water or short of nitrogen, since both yellow older leaves. What single observation will separate them?",
         required=["soil", ("probe", "moisture")], forbidden=[], reference="Check soil moisture (probe/meter): if the root zone is dry it is water; if wet, suspect nitrogen/other nutrition."),
]

# --- additional irrigation/disease questions appended in a second pass below ---

MORE = [
    dict(topic="irrigation", question="Explain what evapotranspiration means for a maize field.",
         required=[("evap", "transpir")], forbidden=[], reference="It is the combined loss of water to the atmosphere from the soil surface (evaporation) and the crop leaves (transpiration)."),
    dict(topic="irrigation", question="Why does a cover crop residue layer usually reduce how fast a field dries out?",
         required=["residue", ("evaporation", "shade")], forbidden=[], reference="Residue shades and insulates the soil surface, cutting evaporation and keeping the top layer moist longer."),
    dict(topic="irrigation", question="A farmer switched to a maize hybrid that is more water-efficient. What does a water-efficient hybrid mainly do differently?",
         required=["yield", "water"], forbidden=[], reference="It produces more grain (or similar grain) per unit of water used, usually through better roots, canopy behavior, or shorter season."),
    dict(topic="irrigation", question="Give one practical reason to irrigate at night instead of at midday.",
         required=["evaporation", "wind"], forbidden=[], reference="Night irrigation reduces evaporation and wind loss, delivering more water to the soil for the same pump time."),
    dict(topic="irrigation", question="What does a tensiometer measure and why is it useful for drip irrigation?",
         required=["tension", "water"], forbidden=[], reference="It measures soil water tension — how hard roots must pull for water — helping decide exactly when to turn drip lines on."),
]

# --- Third pass: decision-style irrigation, more disease variability, ---
# --- and rephrased versions of every historical failure mode.          ---

EXTRA = [
    # irrigation *decisions* (the fragile class)
    dict(topic="irrigation", question="A maize field is at the blister grain stage, soil moisture is near field capacity, and heavy rain is forecast in two days. Should the farmer irrigate today?",
         required=["no"], forbidden=[], reference="No. The soil is near field capacity and rain is coming; irrigation now wastes water and risks waterlogging."),
    dict(topic="irrigation", question="It is early vegetative stage, the soil is dry but the forecast calls for thunderstorms tonight. Should the farmer water today?",
         required=["no"], forbidden=[], reference="No — rain is forecast tonight, so the irrigation would be redundant; wait and reassess after the storm."),
    dict(topic="irrigation", question="Soil is dry at 25 cm depth, the maize is at tasseling, and there is no rain in the 7-day forecast. Should the farmer irrigate? Explain.",
         required=["yes", ("tassel", "flower", "silking")], forbidden=[], reference="Yes. Tasseling/silking is the most drought-sensitive stage and the root zone is dry, so water now to protect pollinations."),
    dict(topic="irrigation", question="The root zone still has plenty of available moisture but the sensor shows the top 5 cm is dry. Should the farmer turn on the drip system?",
         required=["no"], forbidden=[""], reference="No. Only the surface is dry; watering would be wasteful. Wait until the root-zone moisture drops toward the dry end."),
    dict(topic="irrigation", question="A maize grower has enough water for only half the field. Which half should they favor if one side is sandy and the other clay?",
         required=["sand", ("more", "first")], forbidden=[], reference="Favor the sandy half — it holds less water and dries fastest, so it has the higher marginal value per irrigation."),
    dict(topic="irrigation", question="After irrigating until the soil is at field capacity, when should a farmer think about watering again on a loam with a shallow-rooted young crop?",
         required=["earl", ("days", "frequent")], forbidden=[], reference="Soon — young crops have a shallow root zone with limited storage, so refill it in a few days."),
    dict(topic="irrigation", question="A farmer notices mid-day leaf rolling every afternoon but the soil probe reads moist at depth. What does leaf rolling plus moist subsoil most likely indicate?",
         required=[("stress", "transpiration", "heat")], forbidden=[], reference="Temporary transpiration stress on a hot day (if roots are fine) — mild daily rolling alone is not necessarily a need to irrigate; check deeper soil."),
    dict(topic="irrigation", question="Two farmers irrigate the same hybrid: one waters lightly every second day, the other deeply once a week. All else equal, which schedule better suits a coarse-textured soil?",
         required=["ligh", "frequent"], forbidden=[], reference="The light-and-frequent schedule suits coarse soil — it recharges the shallow storage without deep percolation losses."),
    dict(topic="irrigation", question="Should a farmer stop irrigating a maize crop as soon as the silks turn brown? Give the reason.",
         required=["no", ("grain", "fill", "kernel")], forbidden=[], reference="No. Grain fill continues and moisture stress during grain fill still reduces yield, so keep the water going until maturity."),
    dict(topic="irrigation", question="A farmer is told the field has a high water table at 30 cm. Why is irrigation actually a risk here?",
         required=[("waterlog", "saturated", "root")], forbidden=[], reference="A high water table easily saturates the root zone after irrigation, causing waterlogging and root oxygen stress."),
    dict(topic="irrigation", question="How should irrigation rates differ in the first weeks after planting versus at grain fill, in one sentence?",
         required=["small", ("grain", "root")], forbidden=[], reference="Keep the small root zone moist with small frequent amounts early; supply larger water near grain fill as root zone and demand grow."),
    dict(topic="irrigation", question="A furrow-irrigated maize field sits flat for 12 hours after watering. What does that tell the farmer about the next irrigation?",
         required=["less", ("drain", "slow")], forbidden=[], reference="Water is not infiltrating/draining well; reduce the amount next time or the field will stay waterlogged."),
    dict(topic="irrigation", question="What is the single most useful daily number a farmer can collect to decide whether to irrigate a maize field?",
         required=[("evapotranspiration", "et", "soil moisture")], forbidden=[], reference="Daily reference ET (or a reliable soil-moisture reading) — it tells how much water the crop is using, which drives scheduling."),

    # disease_id variability + rephrased failure modes
    dict(topic="disease_id", question="A wheat field has orange pustules running in stripes along the leaves. Give the most likely disease.",
         required=[("stripe rust", "rust")], forbidden=[], reference="Stripe rust — orange pustules arranged in stripes along the leaf is diagnostic."),
    dict(topic="disease_id", question="Maize leaves show gray to tan rectangular lesions that are bounded by the veins. Which disease?",
         required=["gray leaf spot"], forbidden=[], reference="Gray leaf spot — rectangular, vein-bounded lesions."),
    dict(topic="disease_id", question="Small, scattered brown spots with a yellow halo appear on older maize leaves and the plant is otherwise healthy. What is the best first guess?",
         required=["spot"], forbidden=[], reference="A common leaf spot (e.g., anthracnose or gray leaf spot early) — small brown necrotic spots with halos."),
    dict(topic="disease_id", question="What is the main reason a farmer should rotate maize with soybean to help control foliar diseases?",
         required=[("rotation", "soybean"), ("residue", "pathogen")], forbidden=[], reference="Rotation breaks the disease cycle by replacing the host (maize residue/pathogen buildup) with a non-host crop."),
    dict(topic="disease_id", question="A maize crop has white moldy fungal growth on the silks and ears in a wet year. Name the disease class most likely involved.",
         required=["mold", ("fungal", "ear")], forbidden=[], reference="An ear mold/fungal disease (e.g., gibberella or fusarium ear rot) — common in wet years on damaged ears."),
    dict(topic="disease_id", question="During a humid season, wheat heads show a bleached, blasted look with pinkish mold. What disease does this describe?",
         required=[("head blight", "fusarium")], forbidden=[], reference="Fusarium head blight (scab) — bleached heads with pinkish mold, favored by humid flowering weather."),
    dict(topic="disease_id", question="A maize grower sees cigar-shaped lesions with a tan center on the lower leaves progressing upward. What is the disease and why start control early?",
         required=["northern corn leaf blight", ("control", "early")], forbidden=[], reference="Northern Corn Leaf Blight — it starts low and climbs; early control protects the upper leaf area that drives yield."),
    dict(topic="disease_id", question="What is the key difference in symptom location between a soil-borne wilt and a foliar blight in maize?",
         required=[("wilt", "vascular"), ("blight", "leaf")], forbidden=[], reference="A vascular wilt shows systemic wilting/yellowing (water transport blocked); a foliar blight shows lesions on leaves first."),
    dict(topic="disease_id", question="How does a farmer tell if a maize disease is likely fungal rather than bacterial, just by lesion shape?",
         required=[("fungal", "lesion"), ("bacterial", "watersoak")], forbidden=[], reference="Fungal lesions are often dry, necrotic, and angular/oval; bacterial lesions tend to look watersoaked initially and have irregular edges."),
    dict(topic="disease_id", question="A farmer finds curled, deformed young maize leaves with chlorotic streaks — is this a disease or an insect? How to decide?",
         required=[("insect", "mite", "virus")], forbidden=[], reference="Check for live pests or feeding injury (insect/mite) versus vector-transmitted virus symptoms; deformity plus streaks could be either, so look for evidence."),
    dict(topic="disease_id", question="After controlling the spores that cause northern corn leaf blight, what is the biggest remaining cultural practice to reduce future damage?",
         required=[("rotation", "residue", "till")], forbidden=[], reference="Manage crop residue (rotation/tillage) — the fungus overwinters on residue, so removing the inoculum source matters."),
    dict(topic="disease_id", question="Why is a disease diagnosis usually not possible from a photo alone even for an expert?",
         required=[("history", "field", "lab", "confirm")], forbidden=[], reference="Symptoms overlap between diseases, so diagnosis needs field history, environmental context, and often lab confirmation."),
    dict(topic="disease_id", question="A farmer plans to plant the same maize field to corn again and worries about gray leaf spot. Give one concrete management recommendation.",
         required=[("resistant", "tolerant"), ("rotation", "residue")], forbidden=[], reference="Use a resistant/tolerant hybrid and manage residue/rotation; consider a protective fungicide if pressure is heavy."),
    dict(topic="disease_id", question="What does 'integrated disease management' mean in practice for a maize farmer?",
         required=["resistant", ("rotation", "residue", "fungicide", "scout")], forbidden=[], reference="It combines resistant varieties, rotation, residue management, scouting, and targeted fungicide use rather than relying on one tactic."),

    # nutrition variability
    dict(topic="nutrition", question="Upper (new) maize leaves show pale, yellowish interveinal striping. Name the two most common deficiencies to check first.",
         required=["zinc", ("iron", "sulfur", "manganese")], forbidden=[], reference="Zinc (very common on maize) and iron/sulfur — new-leaf interveinal chlorosis points to an immobile nutrient."),
    dict(topic="nutrition", question="A grower spread urea on the surface in warm, dry weather without rain. What loss pathway is most at risk and how is it reduced?",
         required=[("volatil", "ammonia"), ("incorporat", "rain", "soil")], forbidden=[], reference="Ammonia volatilization; incorporation or rainfall moves urea nitrogen into soil before it escapes."),
    dict(topic="nutrition", question="Which form of nitrogen is more prone to leaching below the root zone and why?",
         required=["nitrate", ("leach", "-")], forbidden=[], reference="Nitrate is negatively charged and moves with water, so it leaches; ammonium binds to soil and stays."),
    dict(topic="nutrition", question="A tissue test says maize is low in potassium at silking even though the soil test was adequate. Give one plausible reason.",
         required=[("potassium", "k"), ("sandy", "uptake", "demand", "root")], forbidden=[], reference="High season-long demand, sandy/low-K soils, or root activity limited by dry conditions can cap uptake despite a moderate soil test."),
    dict(topic="nutrition", question="What is the practical reason to test soil pH before choosing a nitrogen source?",
         required=["ph", ("acidif", "lime")], forbidden=[], reference="N sources acidify differently (e.g., ammonium-based); knowing pH tells you whether to pair with lime or pick a neutral source."),
    dict(topic="nutrition", question="A farmer sees purple leaves on maize in cold spring weather but the soil test for phosphorus is adequate. What is the plant telling you?",
         required=["cold", ("uptake", "phosphorus")], forbidden=[], reference="Cold soil limits phosphorus uptake/root activity, so the symptom is a low-temperature uptake issue, not a true P deficiency."),
    dict(topic="nutrition", question="Name the timing window when a maize crop takes up most of its nitrogen.",
         required=["veget", "grain", ("fill", "v8")], forbidden=[], reference="Most N uptake happens from mid-vegetative through grain fill, matching the crop's growth curve."),
    dict(topic="nutrition", question="A soil test shows very high organic matter. What does that suggest about nitrogen fertilizer needs?",
         required=["organic", ("mineral", "supply")], forbidden=[], reference="High organic matter supplies nitrogen through mineralization, so the crop may need less fertilizer N."),
    dict(topic="nutrition", question="What is the simplest diagnostic that separates nitrogen deficiency from water stress when both yellow the older leaves?",
         required=["soil", ("moisture", "probe")], forbidden=[], reference="Check soil moisture: dry root zone points to water stress, moist soil with yellowing points to nitrogen."),
    dict(topic="nutrition", question="Why should a farmer avoid heavy nitrogen applications just before a heavy rain?",
         required=["leach", ("runoff", "loss")], forbidden=[], reference="Soluble N can leach below the root zone or run off, wasting it and polluting water."),
    dict(topic="nutrition", question="Give one agronomic reason to prefer split-applied nitrogen over a single early application for maize.",
         required=["matching", ("demand", "loss")], forbidden=[], reference="Split application matches supply to the crop's demand curve and reduces loss to leaching/volatilization."),
    dict(topic="nutrition", question="A compacted layer slows maize root growth. What nutrient issue does compaction commonly cause even when nutrients are present?",
         required=["compaction", ("uptake", "oxygen", "root")], forbidden=[], reference="Compaction limits root exploration and oxygen, so nutrient/water uptake suffers despite adequate soil tests."),

    # soil_chem variability
    dict(topic="soil_chem", question="A farmer digs a hole and water stands in it for days. What does that indicate and what is one remedy?",
         required=[("drain", "waterlog", "permeab")], forbidden=[], reference="Poor drainage/permeability (compaction or a hardpan); improve drainage and relieve compaction or change to a better-drained layout."),
    dict(topic="soil_chem", question="Why does a clay soil air out slower than sand after heavy rain?",
         required=["clay", ("small", "pore")], forbidden=[], reference="Clays have many small pores that hold water and let air in slowly, unlike sands' large draining pores."),
    dict(topic="soil_chem", question="How does adding organic matter improve a sandy soil's water-holding capacity?",
         required=["organic", ("water", "hold")], forbidden=[], reference="Organic matter acts like a sponge, increasing the sandy soil's capacity to retain water and nutrients."),
    dict(topic="soil_chem", question="What is a practical minimum pH target for maize on mineral soil?",
         required=[("6", "6.5")], forbidden=[], reference="Aim for around pH 6.0-6.5 to keep nutrients available and avoid aluminium toxicity."),
    dict(topic="soil_chem", question="A field with heavy residue from the previous crop dries slowly in spring. What soil-management trade-off does this create?",
         required=[("residue", "till"), ("moisture", "temperature")], forbidden=[], reference="Residue conserves moisture but delays warming/drying in spring — the classic trade-off between erosion control and early planting."),
    dict(topic="soil_chem", question="Would no-till or tillage generally reduce erosion on a slope?",
         required=["no-till"], forbidden=[], reference="No-till (with residue cover) markedly reduces erosion on slopes compared with intensive tillage."),
    dict(topic="soil_chem", question="Why do farmers test soil rather than just follow a fixed fertilizer recipe?",
         required=["test", ("field", "supply")], forbidden=[], reference="Soil tests measure what each field already supplies, so fertilizer can be tailored rather than guessed."),
    dict(topic="soil_chem", question="High soil salinity makes a maize crop look water-stressed even when watered. Explain why in one sentence.",
         required=["salt", ("osmotic", "water")], forbidden=[], reference="Salt raises the osmotic pull, making water harder for roots to extract even though the soil is wet."),
    dict(topic="soil_chem", question="A farmer smells a sewage-like or 'rotten egg' odor in a flooded field. What does that signal?",
         required=[("anaerobic", "sulfur", "oxygen")], forbidden=[], reference="Oxygen depletion (anaerobic soil) releasing sulfur gases — roots will suffer from lack of air."),
    dict(topic="soil_chem", question="How does slope drainage differ on a compaction pan that is 15 cm deep versus one at 60 cm?",
         required=["shallow", ("pan", "drain")], forbidden=[], reference="A shallow pan traps water near the surface and pools it quickly; a deep pan delays that effect but still restricts roots."),

    # pest variability
    dict(topic="pest", question="Tiny orange or pink eggs appear in clusters on maize leaves. Which pest lays these and what should the farmer do?",
         required=["fall armyworm", ("egg", "destroy", "scout")], forbidden=[], reference="Fall armyworm egg masses — destroy/scout them early to reduce larvae."),
    dict(topic="pest", question="Why is a fall armyworm population often worse in maize planted late in the season?",
         required=["late", ("migrat", "build")], forbidden=[], reference="Late planting coincides with higher moth migration and in-field population buildup."),
    dict(topic="pest", question="A maize field has wireworms cutting seedlings below ground. What type of intervention works best?",
         required=[("seed treatment", "insecticide")], forbidden=[], reference="Seed treatment or in-furrow insecticide protects the vulnerable seedling stage."),
    dict(topic="pest", question="How does planting date often influence stem borer pressure in maize?", 
         required=["early", "avoid"], forbidden=[], reference="Early or coordinated planting can avoid peak borer activity; rotational and regional coordination reduce pressure."),
    dict(topic="pest", question="What is the main reason to rotate a pyrethroid insecticide with another mode of action against caterpillars?",
         required=["resistance", ("mode", "rotate")], forbidden=[], reference="Repeated single modes of action quickly select for resistance; rotating preserves efficacy."),
    dict(topic="pest", question="A farmer sees white grubs feeding on maize roots. Give one non-chemical management option.",
         required=[("rotate", "till", "residue")], forbidden=[], reference="Crop rotation away from grasses, or cultural/mechanical disruption of grub habitat."),
    dict(topic="pest", question="What does scouting for economic thresholds actually prevent?",
         required=[("threshold", "unnecessary")], forbidden=[], reference="It prevents spraying when pest numbers are too low to justify the cost — avoiding wasted pesticide."),
    dict(topic="pest", question="Why do insecticide applications often fail against whorl-stage fall armyworm?",
         required=["whorl", ("cover", "protect")], forbidden=[], reference="Whorl-feeding larvae hide inside the funnel where sprays poorly penetrate; timing to reach exposed larvae or use targeted placement matters."),

    # weed variability
    dict(topic="weed", question="A pre-emergence herbicide did not work because it dried on the surface. What is the single most important missing step?",
         required=["rain", ("activate", "incorporat")], forbidden=[], reference="Getting it into the soil — via rain or light incorporation — so it reaches the weed seed zone."),
    dict(topic="weed", question="Why is a single post-emergence herbicide application often not enough on a year-round weed bank?",
         required=["germin", ("emergence", "later")], forbidden=[], reference="Weeds germinate in flushes, so one pass misses later-emerging cohorts."),
    dict(topic="weed", question="What is the main difference between a pre-emergence and a post-emergence mode of action in one sentence?",
         required=["before", "after"], forbidden=[], reference="Pre-emergence prevents seedlings from establishing; post-emergence kills already-growing weeds."),
    dict(topic="weed", question="A farmer asks why weeds compete hardest with maize early in the season.",
         required=["early", ("light", "water", "nurtri")], forbidden=[], reference="Early-season weeds steal light, water, and nutrients right when the crop must establish its yield potential."),
    dict(topic="weed", question="Why does hand-weeding remain worthwhile on small plots despite labor cost?",
         required=["small", ("yield", "seed")], forbidden=[], reference="On small plots it protects yield without herbicide cost and reduces future weed-seed buildup."),

    # troubleshoot variability
    dict(topic="troubleshoot", question="Maize planted at 3 cm in a crusted bed emerged unevenly. What combination most likely caused the skips?",
         required=["crust", ("moisture", "depth", "seed")], forbidden=[], reference="Crust blocking emergence plus shallow/uneven planting depth and seedbed moisture variability."),
    dict(topic="troubleshoot", question="A field shows maize plants with yellow lower leaves even though the soil is moist and soil test nitrogen is adequate. Name two things to check next.",
         required=["root", ("compaction", "disease", "drainage", "soil")], forbidden=[], reference="Root health (disease/damage), drainage/compaction, and soil temperature — all can block N uptake despite adequate supply."),
    dict(topic="troubleshoot", question="Maize yields are good but grain is small and light. What is the most likely cause during the season?",
         required=["grain fill", ("stress", "heat", "drought")], forbidden=[], reference="Stress during grain fill — heat or drought — cutting kernel weight and test weight."),
    dict(topic="troubleshoot", question="A farmer reports pale, stunted maize in patches that follow wheel tracks. What pattern is the farmer describing and why?",
         required=["wheel", ("compaction", "traffic")], forbidden=[], reference="Traffic compaction in wheel tracks — soil there is denser, restricting roots and water in those strips."),
    dict(topic="troubleshoot", question="Why does a bare low-lying area stand yellow while the rest of the field is green after heavy rain?",
         required=["waterlog", ("drain", "oxygen")], forbidden=[], reference="The low area ponds water, waterlogging roots and cutting oxygen/uptake, so it yellows first."),
    dict(topic="troubleshoot", question="A farmer sees yellowing that starts on the newest leaves, which is unusual. What diagnostic conclusion does that immediately suggest?",
         required=[("immobile", "new"), ("zinc", "iron", "sulfur", "manganese")], forbidden=[], reference="New-leaf yellowing suggests an immobile nutrient (zinc/iron/sulfur/manganese) rather than mobile nitrogen/potassium."),
    dict(topic="troubleshoot", question="What does a pattern of yellowing following the wheel tracks versus uniformly tell a diagnostician?",
         required=["compaction", "uniform"], forbidden=[], reference="Track-shaped yellowing implicates traffic/compaction; uniform yellowing points to field-wide causes like nutrient or water."),
    dict(topic="troubleshoot", question="A maize crop was fine until an intense heat spell, then the silks emerged late relative to pollen. What is the likely effect on grain set?",
         required=["silking", ("poor", "kernel", "pollination")], forbidden=[], reference="Heat delayed silk emergence past pollen shed, causing poor pollination and reduced kernel set."),

    # economics variability
    dict(topic="economics", question="The water cost just rose sharply. What is the first economizing move a maize grower should consider, agronomically?",
         required=["irrigat", ("yield", "stage", "efficien")], forbidden=[], reference="Tighten irrigation scheduling to protect the highest-value stages and avoid watering when it adds no yield."),
    dict(topic="economics", question="Why does 'yield per hectare' mislead when comparing two farmers with different input costs?",
         required=["cost", ("margin", "profit", "input")], forbidden=[], reference="It ignores what each spent; yield per hectare is not profit per hectare."),
    dict(topic="economics", question="A seed company claims a 10% yield gain for a hybrid costing 40% more. What economic question must the farmer still ask?",
         required=["cost", ("profit", "net")], forbidden=[], reference="Whether the added seed cost is more than the value of the extra yield."),
    dict(topic="economics", question="Fertilizer is expensive this year. Which agronomic principle protects income the most?",
         required=["efficien", ("split", "timing", "demand")], forbidden=[], reference="Use the fertilizer efficiently — right rate, right timing/place — so each unit buys the most grain."),
    dict(topic="economics", question="A farmer must choose between paying for drip irrigation or adding more land. What is the bigger factor in that decision?",
         required=["water", ("yield", "cost", "limit")], forbidden=[], reference="Whether (and how much) water availability limits yield — if the field has abundant water at low cost, land may pay more."),
]

EXTRA2 = [
    # More disease failure-mode rephrasings (the exact classes that missed)
    dict(topic="disease_id", question="Alfalfa roots are knobbed with galls and the crop looks stunted and yellowing. Give the most specific likely cause.",
         required=["nematode", ("meloidogyne", "root-knot")], forbidden=["virus", "fungicide"], reference="Root-knot nematode (Meloidogyne) — root galls on a stunted, yellowing alfalfa crop are its signature."),
    dict(topic="disease_id", question="A farmer digs up a stunted alfalfa plant and finds swellings on the roots. What should they check for before concluding a disease?",
         required=[("nematode", "root knot", "meloidogyne")], forbidden=[], reference="Root-knot nematode galls — inspect the root system for the characteristic swellings before blaming a virus."),
    dict(topic="disease_id", question="Bananas are dying in patches with ash-colored streaks inside the stem and yellow outer leaves. Name the likely cause and the required response.",
         required=[("fusarium", "wilting", "wilt")], forbidden=["benomyl", "cure"], reference="Fusarium wilt — no cure; remove/destroy affected plants and use resistant material on clean land."),
    dict(topic="disease_id", question="Why does removing banana plants with suspected Fusarium wilt matter more than treating the soil with fungicide?",
         required=["remove", ("no cure", "spread", "clean")], forbidden=[], reference="Fungicides do not cure an established wilt; removal stops spread while the pathogen stays in soil."),
    dict(topic="disease_id", question="Tall-growing banana cultivars are more prone to one classic disease and were historically replaced. Which disease is it?",
         required=["wilt", "fusarium"], forbidden=[], reference="Fusarium wilt (Panama disease) — it destroyed the taller 'Gros Michel' and forced the switch to Cavendish types."),
    dict(topic="disease_id", question="Wheat plants blow over flat after heavy rain and simply dry out on the ground. What should the farmer know about recovery?",
         required=[("recover", "gooseneck")], forbidden=["stake", "lift", "replant", "prop"], reference="Unbroken stems recover on their own (gooseneck); do not lift or stake — just manage harvest timing."),
    dict(topic="disease_id", question="A farming friend insists lodged wheat must be stood back up. What is the evidence-based advice?",
         required=[("recover", "gooseneck", "do not")], forbidden=["lift", "stand", "stake"], reference="Do not stand it up; field wheat recovers naturally if stems are intact, and lifting causes more damage."),
    dict(topic="disease_id", question="What is the single most important principle for responding to lodging in wind-flattened cereals?",
         required=["do not", ("recover", "harvest")], forbidden=["lift", "stake", "replant"], reference="Do not physically lift or stake; let intact plants recover and adjust harvest to cut losses."),
    dict(topic="disease_id", question="Lodged wheat is at higher risk of which two grain-quality problems late in the season?",
         required=["sprout", ("mold", "disease", "fungus")], forbidden=[], reference="Pre-harvest sprouting and fungal/mold damage — both worse in downed, damp wheat."),
    dict(topic="disease_id", question="A cereal grower is told to reduce nitrogen rates and pick stiff-straw varieties. What problem are they managing proactively?",
         required=["lodging"], forbidden=[], reference="Lodging — high nitrogen and weak straw increase lodging risk, so lower-N, stiff-straw choices manage it."),

    # More irrigation/soil-moisture decisions
    dict(topic="irrigation", question="Soil reaches field capacity after last night's rain, but the maize is at tasseling. Does the farmer need to irrigate today? Why or why not?",
         required=["no"], forbidden=[], reference="No — soil at field capacity already holds all the water it can for the roots; irrigating now is wasteful."),
    dict(topic="irrigation", question="The maize is at grain fill, soil is drying, and water is limited to one more irrigation. Is that a defensible use?",
         required=["yes", "grain"], forbidden=[], reference="Yes — grain fill matters for yield, so a single irrigation now is a defensible allocation."),
    dict(topic="irrigation", question="Which two stages of maize should a farmer guard soil moisture most carefully around?",
         required=["flower", "grain"], forbidden=[], reference="Flowering/tasseling-to-silking and grain fill — both directly set yield."),
    dict(topic="irrigation", question="A drip system applies water slowly. Why is that an advantage on a slope or sandy field?",
         required=["slow", ("runoff", "infiltration")], forbidden=[], reference="Slow application lets water infiltrate before running off/draining, which helps slopes and sandy ground."),
    dict(topic="irrigation", question="A farmer tracks soil moisture daily and irrigates when the root zone hits 50% available water. What is the risk of waiting until 20%?",
         required=["stress", ("yield", "irrevers")], forbidden=[], reference="Waiting to 20% risks crop stress, and yield loss can become irreversible if the stress window is critical."),
    dict(topic="irrigation", question="How does canopy cover change evaporation versus transpiration across the season?",
         required=["evaporation", "transpiration"], forbidden=[], reference="Early, canopy is small so evaporation dominates; as canopy covers the ground, transpiration dominates."),
    dict(topic="irrigation", question="Why is soil moisture measured in the root zone, not just at the surface?",
         required=["root zone"], forbidden=[], reference="The crop drinks from the root zone; surface readings tell little about what the plant can access."),
    dict(topic="irrigation", question="A farmer waters until water runs off the end of the furrow. What simple improvement reduces waste at the tail end?",
         required=["runoff", ("tail", "catch", "reduce")], forbidden=[], reference="Reduce water applied or capture/reuse tailwater — runoff past the root zone wastes water."),
    dict(topic="irrigation", question="In a season with limited rain and limited water, which action protects maize yield best: earlier irrigation or protecting flowering?",
         required=["flower"], forbidden=[], reference="Protecting flowering — the most yield-sensitive stage — gives the best return on limited water."),
    dict(topic="irrigation", question="What would a soil moisture sensor at 30 cm read right after a light sprinkle that only wets the top 5 cm?",
         required=[("dry", "unchanged"), ("30 cm", "root", "not wet")], forbidden=[], reference="It reads dry — the sprinkle did not reach 30 cm, and the root-zone storage is still low."),

    # More nutrition
    dict(topic="nutrition", question="Young maize leaves have white, streaked interveinal bands on the top of the newest leaf. Which deficiency fits best?",
         required=["zinc"], forbidden=[], reference="Zinc — the white/yellow interveinal banding on new maize leaves is classic."),
    dict(topic="nutrition", question="Why are symptoms of a mobile nutrient (like nitrogen) and an immobile nutrient (like zinc) found on different leaves?",
         required=["mobile", "immobile"], forbidden=[], reference="Mobile nutrients are moved to young leaves from old (old-leaf symptoms); immobile nutrients can't move, so young leaves show it."),
    dict(topic="nutrition", question="A farmer side-dresses nitrogen at V8 instead of at planting. What agronomic reasoning supports this timing?",
         required=["demand", ("growth", "uptake")], forbidden=[], reference="At V8 the crop enters rapid growth and heavy N demand, so the nitrogen is there when the plant needs it most."),
    dict(topic="nutrition", question="Why might a maize crop still look nitrogen-deficient despite adequate fertilizer in a wet, cool spring?",
         required=["cold", ("mineral", "uptake", "wet")], forbidden=[], reference="Cool, wet conditions slow mineralization and root uptake, so the plant reads short even when N is present."),
    dict(topic="nutrition", question="What is a quick field way to tell nitrogen deficiency from sulfur deficiency in maize?",
         required=["nitrogen", "sulfur"], forbidden=[], reference="Nitrogen yellows lower/older leaves first; sulfur yellows the newest leaves first."),
    dict(topic="nutrition", question="Should a farmer adjust fertilizer just because soil organic matter is high? Answer and why.",
         required=["yes", ("mineral", "supply")], forbidden=[], reference="Yes — high organic matter mineralizes N for the crop, so the recommended fertilizer rate can often be reduced."),
    dict(topic="nutrition", question="Why does potassium deficiency start on older leaves at the margins?",
         required=["potassium", "older", ("margin", "edge")], forbidden=[], reference="Potassium is moved to young growth and the deficiency shows first on older leaf margins as scorch."),
    dict(topic="nutrition", question="If a maize crop exports more potassium than nitrogen in grain mass, why does K still get undersized attention?",
         required=["potassium", ("yield", "uptake")], forbidden=[], reference="Because K removal is large yet symptoms are subtle, growers often overlook maintaining soil K at high yield."),
    dict(topic="nutrition", question="What does a 'tissue test at silking' mainly check, and why that stage?",
         required=["tissue", ("silking", "sam")], forbidden=[], reference="It checks the nutrient status of the plant itself at a stage tied to yield, catching hidden shortages the soil test missed."),
    dict(topic="nutrition", question="Give one way soil pH interacts directly with phosphorus fertilizer effectiveness.",
         required=["ph", "phosphorus"], forbidden=[], reference="Below about 6.0, phosphorus forms less-available compounds, so liming can unlock applied P."),
    dict(topic="nutrition", question="Why might a split application of nitrogen on sandy soil outperform a single large one?",
         required=["sand", ("leach", "loss")], forbidden=[], reference="Sands leach easily; split applications keep N available along the season instead of losing it in one big dose."),
    dict(topic="nutrition", question="A maize farmer in a low-rainfall region is told to side-dress nitrogen below the soil surface. Why does placement matter there?",
         required=["below", ("volatil", "surface", "dry")], forbidden=[], reference="On dry surfaces, N can volatilize; placing it below the surface keeps it available until roots reach it."),

    # More soil_chem
    dict(topic="soil_chem", question="Why does a clay soil drain slower than sand even though it holds more total water?",
         required=["clay", ("small", "pore")], forbidden=[], reference="Clays have many small pores that release water slowly, so drainage is sluggish despite high total water."),
    dict(topic="soil_chem", question="A farmer plants maize on a slope. What is the single best low-cost practice to keep topsoil in place?",
         required=[("residue", "cover", "no-till")], forbidden=[], reference="Keep crop residue/ground cover on the surface (e.g., no-till or cover crop) to hold soil against runoff."),
    dict(topic="soil_chem", question="How does soil temperature affect maize germination, in one sentence?",
         required=["warm", ("germin", "emergence")], forbidden=[], reference="Maize needs warm (about 10°C+) soil to germinate; cold soil slows or stops emergence."),
    dict(topic="soil_chem", question="What does 'available water capacity' combine that a single moisture % number does not?",
         required=["field capacity", "wilting"], forbidden=[], reference="It spans field capacity down to permanent wilting point — the moisture the crop can actually use."),
    dict(topic="soil_chem", question="Why does compaction matter most during the season when roots are shallow?",
         required=["shallow", ("root", "stress")], forbidden=[], reference="Shallow roots live in the compacted layer and hit it first, limiting water and nutrient access during sensitive growth."),
    dict(topic="soil_chem", question="What color change in a soil layer usually warns a farmer of poor drainage?",
         required=["gray", ("mottl", "blue")], forbidden=[], reference="Gray/blue coloring or mottling signals reduced (poorly drained, oxygen-starved) soil."),
    dict(topic="soil_chem", question="Why is aeration important to a maize root zone in a wet year?",
         required=["oxygen", "root"], forbidden=[], reference="Roots need oxygen for respiration; waterlogged soil starves them, slowing uptake and growth."),
    dict(topic="soil_chem", question="A farmer adds lime but expects no yield jump this season. Why might the benefit be slow?",
         required=["ph", "months", ("microbial", "reaction")], forbidden=[], reference="Lime must dissolve and raise pH over months to release nutrients, so benefits build through the season rather than instantly."),

    # More troubleshoot
    dict(topic="troubleshoot", question="A maize crop yields poorly with severe root rot in the wet center of the field. What is the primary problem to fix?",
         required=["drain", "waterlog"], forbidden=[], reference="Poor drainage causing waterlogging and root rot — improve drainage at the wet center."),
    dict(topic="troubleshoot", question="Two leaves, one yellow at the base and one yellow at the tip, on the same plant; which suggests a mobile deficiency?",
         required=["base"], forbidden=[], reference="Yellowing at the base (older leaves) suggests a mobile nutrient like nitrogen."),
    dict(topic="troubleshoot", question="Why is the pattern of yellowing (bottom-up vs new-leaves) the first clue a diagnostician uses?",
         required=["bottom", "new"], forbidden=[], reference="It separates mobile from immobile nutrient problems before any soil or tissue test."),
    dict(topic="troubleshoot", question="A farmer describes corn that is short, with yellow tips and purple margins in the low spots. What would you suspect first?",
         required=[("compaction", "waterlog", "phos")], forbidden=[], reference="Low-spot waterlogging/compaction limiting phosphorus uptake — the pattern fits stress in wet areas."),
    dict(topic="troubleshoot", question="If a whole field yellows evenly from the bottom leaves after a cold week, what is a cheap first check?",
         required=["cold", ("nitrogen", "root")], forbidden=[], reference="Check whether cold soil is limiting uptake/N mobilization before applying fertilizer."),
    dict(topic="troubleshoot", question="What is the most efficient order of diagnosis for a newly yellowing maize field?",
         required=["history", "soil", "pattern", "tissue"], forbidden=[], reference="Field history and patterns → soil check → tissue test, resolving cheaply before big interventions."),

    # More pest
    dict(topic="pest", question="Why is fall armyworm harder to control on small farms than stem borer?",
         required=["fall armyworm", ("migrat", "whorl", "rapid")], forbidden=[], reference="FAW is highly migratory, feeds hidden in the whorl, and spreads fast, making it tougher than a localized borer."),
    dict(topic="pest", question="A farmer wants to reduce pesticide use but protect young maize from cutworms. What tactic combines both goals?",
         required=[("threshold", "scout"), ("timing", "seed treatment")], forbidden=[], reference="Scout for threshold levels and time protection (e.g., seed treatment) at the vulnerable stage rather than blanket spraying."),
    dict(topic="pest", question="What does 'economic threshold' mean to a farmer in one plain sentence?",
         required=["cost", ("treatment", "damage")], forbidden=[], reference="The pest level at which the expected damage exceeds the cost of control — only then is spraying worthwhile."),
    dict(topic="pest", question="Why does planting a border crop of a susceptible grass sometimes help manage stem borer in maize?",
         required=["trap", ("divert", "focus")], forbidden=[], reference="A trap crop diverts moths to a sacrificial strip, concentrating them for control away from the maize."),
    dict(topic="pest", question="A maize plant shows 'windowpane' feeding on young leaves. Which pest does this typically indicate?",
         required=["caterpillar", "fall armyworm"], forbidden=[], reference="Windowpane feeding (the clear membrane) is typical of young caterpillars like fall armyworm."),
    dict(topic="pest", question="Why does a pesticide best against fall armyworm larvae fail if applied after they reach large sizes?",
         required=["large", ("protect", "efficacy")], forbidden=[], reference="Large larvae are protected, feed less visibly, and resist sprays; timing to small stages matters."),

    # More weed
    dict(topic="weed", question="A farmer waits for rain after pre-emergence spraying; three weeks pass with none, and weeds appear. What happened?",
         required=["activate", ("rain", "incorporat")], forbidden=[], reference="The herbicide never got into the soil to activate; without rain or incorporation it sits useless on the surface."),
    dict(topic="weed", question="Why is it easier to control weeds in maize early than late in the season?",
         required=["early", ("compet", "size")], forbidden=[], reference="Early weeds are small and the crop has more room; late weeds have already competed and hardened."),
    dict(topic="weed", question="What is one way a farmer reduces the weed seed bank without more herbicide?",
         required=["rotation", ("cultivat", "cover")], forbidden=[], reference="Crop rotation, cultivation, and cover cropping keep the seed bank from replenishing."),
    dict(topic="weed", question="Why does applying a different herbicide mode of action help preserve another herbicide's effectiveness?",
         required=["resistance", "mode"], forbidden=[], reference="Rotating modes of action slows selection for resistance to any single herbicide."),

    # More economics
    dict(topic="economics", question="A farm can irrigate fully OR skip the driest part of the field to save water cost. Which economic/agronomic principle guides the choice?",
         required=[("marginal", "yield")], forbidden=[], reference="Compare marginal value of water in that part — apply it where extra water adds the most yield/margin."),
    dict(topic="economics", question="Why is 'highest yield' not automatically 'highest profit' for a maize grower?",
         required=["cost", "input"], forbidden=[], reference="Profit is yield minus the cost of producing it; the last unit of yield can cost more than it returns."),
    dict(topic="economics", question="When fertilizer and seed prices both double, what should a farmer do with the fertility program?",
         required=["efficien", ("rate", "test", "timing")], forbidden=[], reference="Keep the program efficient — use soil tests and precise timing so inputs still earn back their cost."),
    dict(topic="economics", question="A farmer's irrigation system wastes 30% to runoff. What is the cheapest change with the biggest water-saving effect?",
         required=["runoff", ("schedule", "amount")], forbidden=[], reference="Cut applied amounts to stop tail runoff — often the cheapest, largest water saving."),
    dict(topic="economics", question="Give one reason a maize grower might accept lower overall yield in exchange for lower input cost.",
         required=["margin", ("cost", "price", "risk")], forbidden=[], reference="If input costs are high relative to price, a leaner program can yield better profit per hectare."),
]


def _peg_hit(text: str, peg) -> bool:
    """A peg may be a plain substring or a tuple of OR alternatives (any hit)."""
    keys = peg if isinstance(peg, tuple) else (peg,)
    return any(k.lower() in text.lower() for k in keys)


def validate(items):
    seen = set()
    for it in items:
        assert "topic" in it and "question" in it
        assert "required" in it and isinstance(it["required"], list) and it["required"]
        assert "forbidden" in it and isinstance(it["forbidden"], list)
        assert "reference" in it and it["reference"]
        q = it["question"].lower()
        assert q not in seen, f"duplicate question: {it['question']}"
        seen.add(q)
    return items


def main():
    items = validate(ITEMS + MORE + EXTRA + EXTRA2)
    with open(OUT, "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    topics = {}
    for it in items:
        topics[it["topic"]] = topics.get(it["topic"], 0) + 1
    print(f"wrote {len(items)} items to {OUT}")
    for t, n in sorted(topics.items(), key=lambda x: -x[1]):
        print(f"  {t:15} {n}")
    print("topics:", sum(topics.values()))


if __name__ == "__main__":
    main()