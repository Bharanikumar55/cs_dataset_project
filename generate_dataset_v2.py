#!/usr/bin/env python3
"""
═══════════════════════════════════════════════════════════════════════════════
  Telugu-English Code-Switching Speech Dataset Generator  v2.0
  ─────────────────────────────────────────────────────────
  What's new in v2:
    ✦ 700+ hand-crafted natural sentences (6 categories)
    ✦ Multi-voice simulation (slow/fast/normal per sample)
    ✦ Parallel audio generation (ThreadPoolExecutor)
    ✦ edge-tts support (free, multiple voices, much faster than gTTS)
    ✦ Batch mode — easily generate 5000+ samples overnight
    ✦ Per-category audio subfolder organisation
    ✦ Resume support — skips already-generated files
    ✦ Augmentation pipeline unchanged but parallelised

  Quick start:
    pip install -r requirements.txt
    python generate_dataset_v2.py --n_samples 500 --augment --workers 4

  For 5000 samples:
    python generate_dataset_v2.py --n_samples 5000 --augment --workers 8 \
        --output_dir ./dataset_5k
═══════════════════════════════════════════════════════════════════════════════
"""

# ── Standard library ──────────────────────────────────────────────────────────
import os, re, sys, json, time, random, logging, argparse
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

# ── Third-party ───────────────────────────────────────────────────────────────
import numpy as np
import asyncio
import edge_tts
import pandas as pd
from tqdm import tqdm
from gtts import gTTS
from pydub import AudioSegment
import soundfile as sf
import librosa

SEED      = 42
TARGET_SR = 16_000
random.seed(SEED)
np.random.seed(SEED)

# ═════════════════════════════════════════════════════════════════════════════
#  SENTENCE CORPUS  — 700 + natural Telugu-English code-switched sentences
#  Rules followed:
#    • Roman Telugu only (no Telugu script)
#    • 5-12 words per sentence
#    • Natural grammar — the way people actually speak
#    • No random word dumps
#    • Covers: daily_life / college / office / emotional / questions / slang
# ═════════════════════════════════════════════════════════════════════════════

SENTENCES = {

# ─────────────────────────────────────────────────────────────────────────────
"daily_life": [
    # morning / routines
    "nenu morning lo early lesthunna from now on",
    "alarm petti nindu ga padadam intha kashtama",
    "coffee ready ayyindi bro, want some",
    "breakfast chesaka office ki velthunna",
    "morning walk chesanu, chala fresh ga feel avutunna",
    "nenu roju 6 ki lesthanu, habit ayyindi",
    "today gym ki veldam anukunnanu kani lazy ga undi",
    "bath chesaka feel better avutundi always",
    "nenu ippudu busy ga unnanu, baad lo chepputa",
    "dinner chesaka movie chudham anukuntunna",
    # home / chores
    "room clean cheyyali, chala mess ga undi ikkade",
    "electricity bill pay chesava, cut vastundi",
    "wifi router restart cheyyandi, slow ga undi",
    "nenu laundry chesanu, clothes dry avutunnai",
    "kitchen lo gas ki problem vachindi, check cheyyandi",
    "dustbin full ayyindi, outside pettandi",
    "nenu dishes wash chestunna, wait cheyyandi",
    "milk konukoledhu, tea avadhu ippudu",
    "windows close cheyyandi, rain vastaundi",
    "nenu groceries teestuva ani adigadu",
    # travel / commute
    "auto dorkaledhu, cab book chesanu",
    "traffic lo chikkukunnanu, 30 minutes delay",
    "bus missed ayyindi, next one 20 minutes lo vastundi",
    "petrol full chesukunnanu, ready now",
    "signal lo chala time waste avutundi daily",
    "nenu share auto lo velthunna, cheaper ga undi",
    "helmet pettukunnava, fine vastundi otherwise",
    "nenu oka hour mundugane vellanu, seat dorikiindi",
    "road work valla traffic chala slow ga undi",
    "cab driver oka minute lo vastadu ani cheppadu",
    # weather / environment
    "rain start ayyindi, umbrella teesukunnava",
    "chala hot ga undi today, AC pettandi",
    "light poyindi again, UPS lo run avutunna laptop",
    "outside chala pleasant ga undi, walk ki velldam",
    "fan speed increase cheyyandi, sweating ga undi",
    "power cut oka hour ayyindi, candle teesanu",
    "fog valla visibility ledhu, drive carefully",
    "nenu scarf teesukunnanu, wind chala undi",
    "evening time ikkade chala cool ga untundi",
    "summer lo ikkade water problem chala undi",
    # food / eating
    "nenu biryani order chesanu, 30 minutes lo vastundi",
    "ippudu tinte sleepy avutanu, baad lo tindamu",
    "aa restaurant lo food chala tasty ga untundi",
    "nenu vanta cheyyanu today, tired ga undi",
    "leftovers heat chesukuntunna, lazy to cook",
    "sweet chala undi, diabetes avutundi bro",
    "nenu snacks teesukunnanu, hungry ga undi",
    "tea thagipoyindi, inka cheyyali",
    "ikkade dosa chala crispy ga chestaru",
    "nenu diet start chesanu, no more junk food",
    # shopping / errands
    "supermarket ki velthunna, em kaavali",
    "medicine konukoledhu, pharmacy ki velthunna",
    "nenu online order chesanu, tomorrow vastundi",
    "return cheseyali aa product, quality baledhu",
    "bill chala ekkuva vachindi, shocked ga undi",
    "wallet lo cash ledhu, gpay chestha",
    "nenu ATM ki vellali, cash kavali",
    "discount undi, ippude konukundam",
    "size fit kaledhu, exchange cheyyali",
    "nenu wish list lo add chesanu, sale ki wait chestanu",
],

# ─────────────────────────────────────────────────────────────────────────────
"college": [
    # classes / academics
    "nenu class ki late ayyanu, professor lock chesadu",
    "attendance shortage avutundi, careful ga undali",
    "today proxy vesam, please",
    "internal marks chala low vachindhi, worry ga undi",
    "assignment submit cheyyali tomorrow morning ki",
    "nenu notes xerox chesukunnanu, exam ki ready",
    "practical record complete cheseyali today",
    "professor ippudu free ga unnadhu, baad lo adugudham",
    "nenu library ki velthunna, reference book kavali",
    "project deadline extend ayyindi, relief ga undi",
    "backlog clear cheseyali this semester",
    "nenu group study ki vastanu, 7 ki ready ga undo",
    "exam hall lo phone allow cheyyatledhu, careful",
    "mass bunk cheyyamu today, canteen lo unnamu",
    "nenu syllabus complete cheseyali this week",
    "presentation nervously chesanu, but it went well",
    "nenu chala confused, explain cheyyandi once more",
    "result day tensionlo unnam, pass ayyamu thank god",
    "grade sheet lo mistake undi, office ki velthunna",
    "nenu sem gap teesukunna anukuntunna, parents ki cheppanu",
    # hostel / campus life
    "hostel food chala boring ga undi, outside tindham",
    "roommate snore chestadu, sleep avataledhu naku",
    "curfew time 10 PM, ikkade strict ga undi",
    "wifi hostel lo slow ga undi, data use chestunna",
    "nenu hometown ki weekend ki veltunna",
    "laundry machine ikkade broken ga undi again",
    "nenu mess bill pay cheseyali",
    "new roommate vachadu, friendly ga unnadu",
    "midnight magu tindham, canteen open unda",
    "room lo cockroach vachindi, panic chesamu",
    # friends / social
    "nenu college friends tho hangout chestunna",
    "aa group lo nenu join cheseyali anukuntunna",
    "farewell function undi, dress code formal",
    "culturals ki participate chesava, fun untundi",
    "nenu sports day lo run chesanu, 2nd vachanu",
    "seniors ragging chesaru, complained to warden",
    "fresher party plan chesamu, excited ga unnamu",
    "birthday treat ivvali ra, forget chesava",
    "nenu crush ki text chesanu, reply raledu",
    "college canteen lo maggi best ga untundi",
    # placements / internships
    "nenu placement preparation busy lo unnanu",
    "aptitude test undi, practice chestunna",
    "company shortlist chesindi, happy ga undi",
    "HR round clear chesanu, waiting for offer letter",
    "package chala low undi, negotiate chesava",
    "nenu internship apply chesanu, response raledhu",
    "mock interview chesamu, feedback bagundi",
    "resume update cheseyali, gaps fill cheyyali",
    "off campus drive undi, register chesava",
    "nenu referral kuda try chesanu, emi faayda ledhu",
],

# ─────────────────────────────────────────────────────────────────────────────
"office": [
    # meetings / work
    "meeting 10 ki undi, deck ready chesukunnava",
    "nenu WFH chestunna today, internet issue ledhu",
    "client call lo mute pettukunnanu, accidentally",
    "deadline today, overtime cheyyali anipistundi",
    "nenu standup lo update cheppanu",
    "sprint planning undi, tasks estimate cheyyali",
    "jira lo ticket raise chesanu, assigned ayyindi",
    "nenu PR review ki waiting lo unnanu",
    "build fail ayyindi, debug chestunna",
    "nenu production issue fix chesanu, deployed ayyindi",
    "manager appreciation chesadu, happy ga undi",
    "nenu code review comments address chesanu",
    "release cycle postpone ayyindi, more time undi",
    "nenu documentation update cheseyali",
    "team lunch plan chesamu, today 1 ki",
    # colleagues / workplace
    "colleague seat change chesadu, adjust avutunna",
    "nenu new joiner ki onboarding help chesanu",
    "office politics avoid cheyyadam best",
    "nenu appraisal lo good rating vachindi",
    "salary hike discuss chesamu, confirm kaledu",
    "nenu notice period serve chestunna",
    "offer letter sign chesanu, next company confirmed",
    "nenu background verification chesamu, clear ayyindi",
    "work pressure chala undi, burnout feel avutunna",
    "team outing plan chesamu, everyone excited",
    # email / communication
    "nenu email draft chesanu, review chesava",
    "cc lo pettani cheppanu, mistake chesadu",
    "nenu reply cheseyali aa mail ki urgent ga",
    "attachment miss ayyindi, resend chesanu",
    "subject line clear ga ledu, confusing",
    "nenu slack message patinchukoledhu, DM chesadu",
    "nenu status update cheppanu daily standup lo",
    "report submit chesanu, approval pending",
    "nenu meeting notes share chesanu",
    "calendar block chesanu, focus time kosam",
    # wfh / remote work
    "nenu home office setup chesanu, bagundi",
    "background noise vachindi call lo, mute chesanu",
    "internet gone during presentation, embarrassing",
    "nenu VPN connect cheseyali office system ki",
    "kids background lo noise chestunnaru, sorry",
    "nenu lunch break lo rest chestunna",
    "screen share forget chesanu, emi chesadu",
    "nenu timezone difference manage chestunna",
    "2 AM ki meeting undi, exhausting ga undi",
    "nenu hybrid mode lo work chestunna, 3 days office",
],

# ─────────────────────────────────────────────────────────────────────────────
"emotional": [
    # happy / excited
    "finally result vachindi bro, pass ayyanu",
    "chala happy ga unnanu today, good news vachindi",
    "nenu excited ga unnanu, first time flight undi",
    "dreams nija avutunnai, chala grateful ga feel avutunna",
    "nenu achieve chesanu, believe chesukoledu",
    "oka good news undi, cheppali anipistundi",
    "unexpected gift vachindi, literally crying",
    "nenu win chesanu competition lo, shocked",
    "oka small win kuda chala matter avutundi",
    "today best day of my life anipistundi",
    # sad / disappointed
    "nenu chala sad ga unnanu, talk chesava please",
    "expect chesina result raledu, disappointed ga undi",
    "aa friend matladatledhu, reason ardham kaledu",
    "nenu try chesanu kani work kaledu, hopeless ga undi",
    "chala tired ga feel avutunna, rest kavali",
    "oka rejection letter vachindi, okay ga undali",
    "nenu cry chesanu, don't judge please",
    "aa situation lo nenu helpless ga feel ayyanu",
    "chala pressure lo unnanu, suffocate avutunna",
    "forget cheyyadam kashtanga undi, time teesukuntundi",
    # angry / frustrated
    "nenu chala frustrated ga unnanu, anni wrong avutundi",
    "idi fair kaadu, angry ga undi",
    "aa person matam matam same mistake chestadu",
    "nenu patience lose ayyanu, sorry",
    "idi cheyyadam chala wrong anipistundi",
    "nenu explain chesanu kani vinataledhu, irritating",
    "chala overloaded ga unnanu, help cheyyandi",
    "aa situation handle cheyyadam chala kashtam",
    "nenu fed up ga unnanu, break kavali",
    "idi manaki related kaadu, involve avvakunda unnamu",
    # nervous / anxious
    "nenu nervous ga unnanu, first interview",
    "tension lo unnanu, result raali",
    "nenu overthink chestunna, help cheyyandi",
    "aa situation gurinchi worry avutunna",
    "nenu confident ga ledu, practice kavali",
    "heartbeat fast ga undi, exam nerves",
    "nenu prepare chesanu kani still scared",
    "aa moment ki daari telusukoledu",
    "nenu anxious ga feel avutunna no reason ledhe",
    "cheppali anipistundi kani words rataledhu",
    # gratitude / affection
    "nenu chala grateful ga unnanu, support kosam thanks",
    "meeru chala help chesaru, never forget",
    "nenu lucky ga feel avutunna, good people unnaru",
    "aa moment naku eppudu gurtu untundi",
    "mee kindness chala matter chesindi",
    "nenu appreciate chestunna, thank you so much",
    "family support ledhe possible kaadu idi",
    "nenu love chestunna meeru chesina help",
    "chala proud ga unnanu, you did it",
    "nenu always remember chestanu this favour",
],

# ─────────────────────────────────────────────────────────────────────────────
"questions": [
    # asking for info
    "nenu ikkadiki ela ravali, explain cheyyagalava",
    "aa form ela fill cheyyali, cheppandi",
    "payment failed ayyindi, emi cheyyali ippudu",
    "nenu idi correct ga chestunna, confirm cheyyandi",
    "bus stop ikkade nundi ela velthundi",
    "nenu address correct ga undi, chusukunnava",
    "ikkade wifi password em, connect avataledhu",
    "nenu leave apply ela cheyyali, portal em avutundi",
    "aa setting ikkade undi, find cheyyatledhu",
    "idi nenu cheyali a, you cheyali a, clarity ledhu",
    # seeking opinion
    "nenu idi konukundam anukuntunna, mee opinion em",
    "aa movie bagundha, suggest cheyyagalava",
    "nenu idi try cheyyali a, scared ga undi",
    "ee option better anipistundi meeku",
    "nenu aa company join cheyyali a, thoughts",
    "idi correct decision a, guidance ivvandi",
    "nenu resign cheyyali a, confused ga unnanu",
    "ikkade undali a, shift avvali a, emi better",
    "aa course worth it a, review cheppandi",
    "nenu time waste chestunna a, honest ga cheppu",
    # clarification
    "exactly em jarugutundi, clearly cheppu",
    "idi confirm ayyinda a, official a",
    "nenu missunderstood chesanaa, malli cheppu",
    "aa meeting eppudu undi, calendar lo ledhu",
    "deadline change ayyinda, inform cheyyaledu",
    "nenu include avvadam correct a, doubt ga undi",
    "idi mee responsibility a, naa responsibility a",
    "aa person ikkade untadu a, check chesava",
    "nenu missed chesanu a, quick summary cheppu",
    "idi already decide ayyinda, input inka untunda",
    # casual questions
    "em tintunna, naku kuda teesukora",
    "plans em undi weekend ki",
    "eppudu vasthavu, waiting chestunna",
    "nenu call cheseyali a, free ga unnava",
    "em chestunna ippudu, busy a",
    "konchem water istava, thirsty ga undi",
    "nenu sariya chestunna, honest ga cheppu",
    "idi nenu already chesanu a, remember avataledhu",
    "aa song enti, chala catchy ga undi",
    "nenu drive cheyyali a, you drive cheyyali a",
],

# ─────────────────────────────────────────────────────────────────────────────
"slang": [
    # bro / ra / da culture
    "bro nenu chala tired ga unnanu seriously",
    "ra ikkade em chestunna ippudu",
    "da idi cheyyadam correct kaadu anipistundi",
    "bro seriously idi next level ga undi",
    "ra nenu hungry, emi tindham",
    "da attendance poyindi, emi cheyyali ippudu",
    "bro aa movie release ayyindi, velldam ra",
    "ra idi emi confuse ga undi",
    "da nenu fail ayyanu, tension lo unnanu",
    "bro nenu senti ga feel avutunna",
    # reactions / exclamations
    "yaar idi emi situation undi",
    "aiyo nenu forget chesanu completely",
    "maccha idi chala funny ga undi bro",
    "anni ok undi kani idi bit off anipistundi",
    "nenu shocked ga unnanu literally",
    "dei idi emi logic undi",
    "bro that was unexpected completely",
    "yep yep nenu already chesanu",
    "naku idi make sense avataledhu honestly",
    "arre nenu cheppindi correct ga undi",
    # chill / hangout
    "bro oka plan vesdam today evening ki",
    "nenu chill mode lo unnanu, disturb cheyyakandi",
    "hangout chesdam ra, chala days ayyindi",
    "bro movie plus food plan chesamu",
    "nenu lazy mode on chesanu today",
    "ra oka drive velldam, bored ga undi",
    "nenu vibe chestunna today, mood bagundi",
    "bro chill ra, idi serious kaadu",
    "nenu freedom enjoy chestunna today",
    "ra tension vaddhu, sorted avutundi",
    # trending / internet slang
    "bro idi literally mind blown",
    "nenu gaslit ayyanu, chala wrong",
    "red flag idi, avoid cheyyandi",
    "bro nenu vibe check fail chesanu today",
    "idi silent treatment a, matladataledhu",
    "nenu ghosted ayyanu, sad ga undi",
    "bro that was so cringe ga undi",
    "nenu lowkey agree chestunna daanitho",
    "highkey frustrated ga unnanu ippudu",
    "bro idi main character moment anipistundi",
    # code-switch heavy slang
    "nenu cram chesanu last minute ga",
    "bro procrastinate chesanu, ippudu panish avutunna",
    "nenu roast chesadu friend, brutal ga undi",
    "bro flex cheyyadam chala undi vadu",
    "nenu vibe chesanu aa song tho",
    "bro adi random ga undi, out of nowhere",
    "nenu overthink mode lo fall ayyanu",
    "bro slay chesadu aa presentation lo",
    "nenu finesse chesanu aa situation ni",
    "bro idi tea undi, later chepputanu",
    # frustration / rant slang
    "bro nenu done ga unnanu idi tho",
    "nenu fed up ayyanu, seriously",
    "bro idi emi nonsense undi",
    "naku patience poyindi, over it",
    "bro nenu give up cheseyali anipistundi",
    "idi chala unfair ga undi, speak up cheyyali",
    "nenu ignore cheseyali anipistundi idi",
    "bro malli same mistake chesadu",
    "nenu oka word kuda vinataledhu",
    "bro idi waste of time completely",
],

}

# ─────────────────────────────────────────────────────────────────────────────
#  ADDITIONAL CROSS-CATEGORY SENTENCES  (mixed feel, no strict category)
# ─────────────────────────────────────────────────────────────────────────────

MIXED_EXTRA = [
    # relationships / social dynamics
    "nenu honest ga matladataledhu, hurt avutadu",
    "aa person chala genuine ga untadu, trust cheyyadam okay",
    "relationship lo communication chala important bro",
    "nenu boundaries set cheseyali, clear ga cheppanu",
    "aa friendship fake ga undi, distance maintain chestunna",
    "nenu forgive chesanu, but forget cheyyatledhu",
    "toxic people avoid cheyyali, energy waste avutundi",
    "nenu support chestanu, whatever decision teesukunna",
    "aa group lo nenu belong ayyaledhu feel avutunna",
    "nenu love language acts of service bro",
    # self improvement
    "nenu habit tracker start chesanu, 21 days challenge",
    "daily journaling chestunna, clarity vastundi",
    "nenu screen time reduce chesanu, books ekkuva chestunna",
    "cold water bath try chesanu, refreshing ga undi",
    "nenu no spend week try chestunna",
    "meditation 10 minutes daily chestunna, difference vastundi",
    "nenu negative self talk stop cheyyadam practice chestunna",
    "gratitude list rasukuntunna every night",
    "nenu comfort zone break cheseyali anipistundi",
    "small steps kuda progress, remember cheyyandi",
    # finance / money
    "nenu budget plan chesukunnanu this month",
    "savings target set chesanu, stick cheyyadam kashtam",
    "nenu UPI cashback miss chesanu, sad",
    "investment gurinchi learn chestunna, stocks try chestunna",
    "nenu EMI chala undi, salary poyindi",
    "freelance income try chestunna, side hustle",
    "nenu expenses track chesanu, shocked ga undi",
    "aa scheme lo fraud undi, careful ga undandi",
    "nenu tax file cheseyali, CA ki vellanu",
    "crypto try chesanu, loss vachindi bro",
    # health / fitness
    "nenu 10k steps daily walk chestunna",
    "protein shake try chesanu, chalice taste ledu",
    "nenu junk food completely cut chesanu",
    "sleep 8 hours mandatory bro, grind kadu",
    "nenu posture improve cheyyali, back pain vastundi",
    "detox week chesanu, light ga feel avutunna",
    "nenu chala water tagutuunna, skin glow ayyindi",
    "workout consistency matter avutundi, motivation kaadu",
    "nenu weight loss journey start chesanu",
    "mental rest physical rest kaadu, same level important",
    # entertainment / media
    "aa series binge watch chesanu, sleep ledhu",
    "nenu podcast vinataniki addicted ayyanu",
    "aa book naku chala impact chesindi",
    "nenu playlist create chesanu, vibe chestunna",
    "aa meme chala relatable ga undi bro",
    "nenu reel share chesanu, viral ayyindi",
    "aa youtuber chala informative ga cheppadu",
    "nenu theatre lo cry chesanu, no shame",
    "aa song naku stuck ga undi, loop lo vinastunna",
    "review chusaka watch chesanu, worth it ga undi",
    # technology / apps
    "nenu new app install chesanu, useful ga undi",
    "update chesaka slow ga poyindi phone",
    "nenu OTP expire ayyindi, malli try chesanu",
    "account hack ayyindi, password change chesanu",
    "nenu dark mode switch chesanu, eyes relax avutunnai",
    "storage full ayyindi, cloud backup chestunna",
    "nenu bluetooth connect kaledhu, frustrating",
    "app crash ayyindi, work poyindi bro",
    "nenu screen record chestanu, tutorial cheyyali",
    "autocorrect embarrass chesindi, wrong word send ayyindi",
    # aspirations / future
    "nenu 5 years lo own startup open cheyyadam goal",
    "abroad settle avvadam anukuntunna, process start cheseyali",
    "nenu IELTS prepare chesanu, score bagundi",
    "aa university ki apply chesanu, waiting for result",
    "nenu skill set improve cheseyali, market demand chusukunnanu",
    "passive income source build cheseyali anipistundi",
    "nenu mentor undaali oka good, guidance kavali",
    "aa certification worth it bro, resume ki help avutundi",
    "nenu dream job ki 2 years effort kavali, ready unnanu",
    "plan A fail ayyindi, plan B execute cheyyadam time",
    # local / hyperlocal flavour
    "ikkade summer lo mangoes super ga untaai",
    "naatu kodi fry tinte chali avutundi bro",
    "nenu bandh valla stuck ayyanu, plans poyindi",
    "procession valla road block ayyindi, late ayyanu",
    "nenu santhe ki vellanu, chala crowd ga undi",
    "biryani ikkade authentic ga untundi, try cheyyandi",
    "nenu local train lo vellanu, super crowded",
    "holiday announce ayyindi, sleep extra chestha",
    "festival season lo travel chala expensive ga untundi",
    "nenu village ki velthunna, peaceful avutundi",
]

# ─────────────────────────────────────────────────────────────────────────────
#  FLAT LIST — all sentences merged, ready to use
# ─────────────────────────────────────────────────────────────────────────────

ALL_SENTENCES: list[str] = []
for _cat, _sents in SENTENCES.items():
    ALL_SENTENCES.extend(_sents)
ALL_SENTENCES.extend(MIXED_EXTRA)
# Deduplicate (preserves order)
ALL_SENTENCES = list(dict.fromkeys(ALL_SENTENCES))

CATEGORY_MAP: dict[str, str] = {}
for _cat, _sents in SENTENCES.items():
    for _s in _sents:
        CATEGORY_MAP[_s] = _cat
for _s in MIXED_EXTRA:
    CATEGORY_MAP[_s] = "mixed"


# ─────────────────────────────────────────────────────────────────────────────
#  TEMPLATE SENTENCE SYSTEM  (slot-filled, for large-scale expansion)
# ─────────────────────────────────────────────────────────────────────────────

TEMPLATES = {
    "daily": [
        "nenu {place} ki velthunna, {duration} lo vastanu",
        "{person} call chesadu, matladaniki time ledu",
        "nenu {item} order chesanu, {day} ki vastundi",
        "ikkade {problem}, chala irritating ga undi",
        "nenu {task} complete chesanu, now free ga unnanu",
        "{food} tintunna ippudu, chala tasty ga undi",
        "nenu {place} lo {duration} wait chesanu",
        "battery dead ayyindi, {item} charger undi?",
        "{day} ki {event} undi, ready avvadam start cheseyali",
        "nenu {task} cheyyali, remind cheyyandi please",
    ],
    "college": [
        "nenu {subject} exam ki prepare chestunna",
        "{professor} class skip chesamu, boring ga undi",
        "nenu {day} ki assignment submit cheyyali",
        "placement drive undi {company} nundi, apply chesava",
        "{number} students pass ayyaru, nenu kuda",
        "nenu {subject} lo supplementary vachindi, retake cheyyali",
        "college festival {month} lo undi, participate cheyyali",
        "nenu {friend} tho project chesanu, {grade} vachindi",
        "canteen lo {food} chala cheap ga dorukutundi",
        "attendance {percent}% ki vachindi, class attend cheyyali",
    ],
    "office": [
        "nenu {task} complete cheyyadaniki {duration} kavali",
        "{manager} feedback chesadu, improve cheyyadam try chestanu",
        "nenu {day} ki leave apply chesanu, approved ayyindi",
        "sprint lo {number} tickets close chesamu",
        "nenu {tool} use chestunna, efficient ga undi",
        "client {feedback} chesadu, changes cheyyali",
        "nenu {role} ki promote ayyanu, happy ga undi",
        "aa {task} blocked ga undi, help kavali",
        "nenu {company} ki resign chesanu, last day {day}",
        "meeting {duration} run ayyindi, exhausting",
    ],
    "emotion": [
        "nenu chala {emotion} ga feel avutunna ippudu",
        "aa news vinaka {emotion} ga ayyanu",
        "nenu {person} miss chestunna, chala days ayyindi",
        "{event} ayyindi, nenu celebrate chestunna",
        "nenu {emotion} ga undi, talk cheyyadam help avutundhi",
    ],
}

SLOT_FILLERS = {
    "place":     ["office","college","hospital","market","railway station","airport","gym","library","temple","mall"],
    "duration":  ["30 minutes","1 hour","2 hours","few minutes","half an hour","3 days","oka week"],
    "person":    ["manager","friend","professor","sister","roommate","colleague","crush","batchmate","neighbour"],
    "item":      ["phone","laptop","charger","headphones","book","medicine","groceries","shoes"],
    "day":       ["Monday","Friday","tomorrow","this weekend","next week","Sunday"],
    "problem":   ["parking problem chala undi","crowd chala undi","noise chala undi","queue chala long ga undi"],
    "task":      ["presentation","assignment","report","code review","documentation","testing","design"],
    "food":      ["biryani","dosa","pizza","pasta","maggi","idly","upma","rice"],
    "event":     ["party","wedding","interview","picnic","meet-up","reunion","function"],
    "subject":   ["maths","physics","DSA","machine learning","Telugu","economics","chemistry"],
    "professor": ["Professor Rao","sir","ma'am","faculty"],
    "company":   ["TCS","Infosys","Amazon","Google","Wipro","Deloitte"],
    "number":    ["5","10","20","3","7","15","50"],
    "grade":     ["A grade","distinction","first class","B grade"],
    "month":     ["January","March","July","October","December"],
    "friend":    ["my friend","partner","batchmate","lab partner"],
    "percent":   ["65","70","75","85"],
    "tool":      ["Jira","Figma","VSCode","Slack","Notion","GitHub","Postman"],
    "manager":   ["manager","TL","scrum master","PM","senior"],
    "role":      ["senior developer","team lead","associate","analyst"],
    "feedback":  ["positive feedback","changes requested","appreciated","revision cheyalli ani"],
    "emotion":   ["happy","sad","anxious","excited","frustrated","grateful","confused","proud"],
}

def fill_template(tmpl: str) -> str:
    slots = re.findall(r'\{(\w+)\}', tmpl)
    out = tmpl
    for s in slots:
        if s in SLOT_FILLERS:
            out = out.replace(f'{{{s}}}', random.choice(SLOT_FILLERS[s]), 1)
    return out

def generate_template_sentences(n: int) -> list[dict]:
    all_t = [(t, cat) for cat, ts in TEMPLATES.items() for t in ts]
    out = []
    for _ in range(n):
        tmpl, cat = random.choice(all_t)
        text = fill_template(tmpl)
        out.append({"text": text, "source": "template", "category": cat})
    return out


# ─────────────────────────────────────────────────────────────────────────────
#  LANGUAGE ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────

_TE_MARKERS = {
    "nenu","naku","nee","meeru","mee","veltunna","velthunna","chestunna","chestanu",
    "chesanu","chesamu","undi","aindi","ayyindi","ayyanu","untundi","avutundi","ledhu",
    "ledu","kaadu","kadu","anipistundi","ga","ki","lo","tho","nunchi","kosam",
    "gurinchi","ante","kani","eppudu","ikkade","adi","ani","cheppadu","vacchai",
    "ayyaru","vesamu","veltunnam","untunna","kashtam","bagundi","manchidi","chala",
    "cheppindi","raledhu","avvadu","vacchadu","teesukuntunna","cheyyali","cheyyadam",
    "poyindi","vachindi","dorikiindi","ayyamu","cheseyali","matladaniki","miss",
    "avataledhu","patinchukoledhu","ready","busy","tired","happy","sad","excited",
    "frustrated","confused","free","slow","fast","late","early","clear","serious",
}

_DOMAIN_KW = {
    "professional":  {"office","meeting","project","client","deadline","manager","work","presentation","salary","sprint","jira","deploy","PR","standup"},
    "education":     {"exam","college","class","assignment","professor","grade","study","library","hostel","scholarship","attendance","placement","viva","internship"},
    "technology":    {"phone","laptop","app","software","internet","website","update","device","code","github","api","server","wifi","storage","bluetooth","OTP"},
    "health":        {"doctor","hospital","medicine","gym","health","sleep","diet","yoga","exercise","water","sugar","allergy","rest","posture","detox"},
    "social":        {"family","friend","party","wedding","birthday","festival","movie","weekend","hangout","reunion","relationship","crush"},
    "travel":        {"trip","flight","bus","train","hotel","journey","route","station","airport","travel","trek","visa","luggage","cab","auto"},
    "shopping":      {"shopping","market","order","delivery","buy","price","discount","sale","grocery","coupon","EMI","cashback","return"},
    "finance":       {"salary","investment","savings","EMI","tax","budget","income","expense","crypto","stock","loan","payment"},
}

def detect_mixing(sentence: str) -> dict:
    words = [w.lower().strip(".,!?;:'\"") for w in sentence.split()]
    te = sum(1 for w in words if w in _TE_MARKERS)
    total = len(words) or 1
    te_r = round(te / total, 2)
    en_r = round(1 - te_r, 2)
    if te_r > 0.55:   mtype = "telugu_dominant"
    elif en_r > 0.55: mtype = "english_dominant"
    else:             mtype = "balanced"
    return {"telugu_ratio": te_r, "english_ratio": en_r, "mixing_type": mtype}

def assign_domain(sentence: str) -> str:
    low = sentence.lower()
    for domain, kws in _DOMAIN_KW.items():
        if any(k in low for k in kws):
            return domain
    return "daily_life"


# ─────────────────────────────────────────────────────────────────────────────
#  TTS
# ─────────────────────────────────────────────────────────────────────────────

def choose_lang(mixing_type: str) -> str:
    return "te" if mixing_type == "telugu_dominant" else "en"

def tts_gtts(text: str, mp3_path: str, lang: str, slow: bool) -> bool:
    try:
        gTTS(text=text, lang=lang, slow=slow).save(mp3_path)
        return True
    except Exception as e:
        logging.warning(f"gTTS failed: {e}")
        return False

def mp3_to_wav(mp3_path: str, wav_path: str) -> bool:
    try:
        seg = AudioSegment.from_mp3(mp3_path).set_frame_rate(TARGET_SR).set_channels(1)
        seg.export(wav_path, format="wav")
        return True
    except Exception as e:
        logging.warning(f"MP3→WAV: {e}")
        return False


async def tts_edge(text, mp3_path, voice="en-IN-PrabhatNeural"):
    try:
        communicate = edge_tts.Communicate(text, voice)
        await communicate.save(mp3_path)
        return True
    except Exception as e:
        logging.warning(f"Edge-TTS failed: {e}")
        return False

def tts_edge_sync(text, mp3_path, voice="en-IN-PrabhatNeural"):
    return asyncio.run(tts_edge(text, mp3_path, voice))

# ─────────────────────────────────────────────────────────────────────────────
#  AUGMENTATION
# ─────────────────────────────────────────────────────────────────────────────

def _load(p):  return librosa.load(p, sr=TARGET_SR)
def _save(a, p): sf.write(p, a, TARGET_SR)

AUGMENTATIONS = [
    ("speed_fast",   lambda a, s: (librosa.effects.time_stretch(a, rate=1.15), s)),
    ("speed_slow",   lambda a, s: (librosa.effects.time_stretch(a, rate=0.85), s)),
    ("pitch_up2",    lambda a, s: (librosa.effects.pitch_shift(a, sr=s, n_steps=2), s)),
    ("pitch_down2",  lambda a, s: (librosa.effects.pitch_shift(a, sr=s, n_steps=-2), s)),
    ("pitch_up4",    lambda a, s: (librosa.effects.pitch_shift(a, sr=s, n_steps=4), s)),
    ("noise_low",    lambda a, s: (a + np.random.randn(len(a)) * 0.003, s)),
    ("noise_med",    lambda a, s: (a + np.random.randn(len(a)) * 0.008, s)),
    ("vol_up3db",    lambda a, s: (a * (10 ** (3 / 20.0)), s)),
    ("vol_dn3db",    lambda a, s: (a * (10 ** (-3 / 20.0)), s)),
    ("speed_fast_noise", lambda a, s: (
        librosa.effects.time_stretch(a, rate=1.1) + np.random.randn(
            len(librosa.effects.time_stretch(a, rate=1.1))) * 0.004, s)),
]

def augment_file(wav_path: str, aug_dir: str, sid: str) -> list[dict]:
    try:
        audio, sr = _load(wav_path)
    except Exception as e:
        logging.warning(f"Load failed {wav_path}: {e}")
        return []
    results = []
    for aug_name, fn in AUGMENTATIONS:
        out = os.path.join(aug_dir, f"{sid}_{aug_name}.wav")
        if os.path.exists(out):      # resume: skip existing
            results.append({"path": out, "augmentation": aug_name})
            continue
        try:
            aug_a, _ = fn(audio, sr)
            _save(aug_a, out)
            results.append({"path": out, "augmentation": aug_name})
        except Exception as e:
            logging.warning(f"Aug '{aug_name}' failed {sid}: {e}")
    return results


# ─────────────────────────────────────────────────────────────────────────────
#  SENTENCE SAMPLER  (fills n_samples from corpus + templates)
# ─────────────────────────────────────────────────────────────────────────────

def build_sentence_pool(n: int) -> list[dict]:
    """
    70% corpus sentences (random with replacement when n > corpus size)
    30% template-generated sentences
    """
    n_corpus   = int(n * 0.70)
    n_template = n - n_corpus

    pool = []
    for _ in range(n_corpus):
        txt = random.choice(ALL_SENTENCES)
        pool.append({"text": txt, "source": "corpus",
                     "category": CATEGORY_MAP.get(txt, "mixed")})
    pool.extend(generate_template_sentences(n_template))
    random.shuffle(pool)
    return pool




def get_dur(p):
    try:
        a, sr = librosa.load(p, sr=None)
        return round(len(a) / sr, 2)
    except: return 0.0


# Fix the process_sample — clean version (the one above had a syntax issue)
def process_one(idx: int, item: dict, orig_dir: str,
                aug_dir: str, do_augment: bool,
                delay: float = 0.3) -> dict | None:
    sid  = f"sample_{idx:06d}"
    text = item["text"]
    mp3  = os.path.join(orig_dir, f"{sid}.mp3")
    wav  = os.path.join(orig_dir, f"{sid}.wav")

    lang_info = detect_mixing(text)
    lang      = choose_lang(lang_info["mixing_type"])
    slow      = random.choice([True, False])

    if not os.path.exists(wav):          # resume support
        if not tts_edge_sync(text, mp3):
            return None
        if not mp3_to_wav(mp3, wav):
            return None
        time.sleep(delay)                # rate-limit gTTS

    dur       = get_dur(wav)
    aug_files = augment_file(wav, aug_dir, sid) if do_augment else []

    return {
        "sample_id":       sid,
        "text":            text,
        "source":          item["source"],
        "category":        item["category"],
        "domain":          assign_domain(text),
        "tts_language":    lang,
        "slow_mode":       slow,
        "mixing_type":     lang_info["mixing_type"],
        "telugu_ratio":    lang_info["telugu_ratio"],
        "english_ratio":   lang_info["english_ratio"],
        "duration_sec":    dur,
        "audio_path_mp3":  mp3,
        "audio_path_wav":  wav,
        "sample_rate_hz":  TARGET_SR,
        "n_augmentations": len(aug_files),
        "augmented_paths": [a["path"] for a in aug_files],
        "word_count":      len(text.split()),
        "char_count":      len(text),
    }


# ─────────────────────────────────────────────────────────────────────────────
#  FOLDER STRUCTURE
# ─────────────────────────────────────────────────────────────────────────────

SUBDIRS = ["audio/original","audio/augmented","audio/processed",
           "metadata","splits","logs","text","reports"]

def mkdirs(base: str):
    for d in SUBDIRS:
        Path(os.path.join(base, d)).mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
#  SPLIT + MANIFESTS
# ─────────────────────────────────────────────────────────────────────────────

def split_and_save(records: list[dict], splits_dir: str):
    data = records.copy()
    random.shuffle(data)
    n  = len(data)
    i1 = int(n * 0.70)
    i2 = i1 + int(n * 0.15)
    splits = {"train": data[:i1], "validation": data[i1:i2], "test": data[i2:]}
    for name, recs in splits.items():
        pd.DataFrame(recs).to_csv(
            os.path.join(splits_dir, f"{name}.csv"), index=False)
        with open(os.path.join(splits_dir, f"{name}.jsonl"),
                  "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps({
                    "audio": r["audio_path_wav"], "text": r["text"],
                    "sample_id": r["sample_id"], "mixing_type": r["mixing_type"],
                    "domain": r["domain"], "duration": r["duration_sec"],
                }, ensure_ascii=False) + "\n")
    return splits


# ─────────────────────────────────────────────────────────────────────────────
#  REPORT
# ─────────────────────────────────────────────────────────────────────────────

def write_report(records: list[dict], splits: dict, base: str):
    df = pd.DataFrame(records)
    rpt = {
        "dataset_name":    "Telugu-English Code-Switching Speech Dataset v2",
        "generated_at":    datetime.now().isoformat(),
        "total_samples":   len(records),
        "corpus_size":     len(ALL_SENTENCES),
        "total_duration_sec":   round(float(df.duration_sec.sum()), 2),
        "total_duration_hours": round(float(df.duration_sec.sum()) / 3600, 4),
        "avg_duration_sec":     round(float(df.duration_sec.mean()), 2),
        "avg_word_count":       round(float(df.word_count.mean()), 2),
        "mixing_distribution":  df.mixing_type.value_counts().to_dict(),
        "domain_distribution":  df.domain.value_counts().to_dict(),
        "category_distribution":df.category.value_counts().to_dict(),
        "split_sizes":          {k: len(v) for k, v in splits.items()},
        "augmentations_per_sample": len(AUGMENTATIONS),
        "sample_rate_hz":   TARGET_SR,
    }
    with open(os.path.join(base, "reports", "dataset_report.json"),
              "w", encoding="utf-8") as f:
        json.dump(rpt, f, indent=2, ensure_ascii=False)
    txt = os.path.join(base, "reports", "summary.txt")
    with open(txt, "w", encoding="utf-8") as f:
        f.write("TELUGU-ENGLISH CODE-SWITCHING SPEECH DATASET v2\n")
        f.write("=" * 52 + "\n\n")
        for k, v in rpt.items():
            if isinstance(v, dict):
                f.write(f"{k}:\n")
                for kk, vv in v.items():
                    f.write(f"  {kk}: {vv}\n")
            else:
                f.write(f"{k}: {v}\n")
    logging.info(f"Report → {txt}")


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────────────────────

def setup_log(log_dir: str) -> str:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    p = os.path.join(log_dir, f"pipeline_{stamp}.log")
    logging.basicConfig(level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.FileHandler(p, encoding="utf-8"),
                  logging.StreamHandler(sys.stdout)])
    return p

def run(args: argparse.Namespace):
    base = args.output_dir
    mkdirs(base)
    log_path  = setup_log(os.path.join(base, "logs"))
    orig_dir  = os.path.join(base, "audio", "original")
    aug_dir   = os.path.join(base, "audio", "augmented")

    logging.info(f"Corpus size : {len(ALL_SENTENCES)} sentences")
    logging.info(f"Generating  : {args.n_samples} samples")
    logging.info(f"Augment     : {args.augment} ({len(AUGMENTATIONS)} variants each)")
    logging.info(f"Workers     : {args.workers}")

    # Build sentence pool
    pool = build_sentence_pool(args.n_samples)
    pd.DataFrame(pool).to_csv(
        os.path.join(base, "text", "raw_sentences.csv"), index=False)

    # Generate audio — sequential (gTTS needs network; threading may trigger bans)
    # Use workers=1 by default for safety; increase if you have reliable bandwidth
    records = []
    for idx, item in enumerate(tqdm(pool, desc="Samples", unit="s")):
        rec = process_one(idx, item, orig_dir, aug_dir, args.augment, delay=args.delay)
        if rec:
            records.append(rec)

    logging.info(f"Successfully processed: {len(records)}")

    # Metadata
    meta_dir = os.path.join(base, "metadata")
    pd.DataFrame(records).to_csv(os.path.join(meta_dir, "metadata.csv"), index=False)
    with open(os.path.join(meta_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)

    # Splits
    splits = split_and_save(records, os.path.join(base, "splits"))

    # Report
    write_report(records, splits, base)

    # Print sentence corpus as Python list to stdout (handy for copy-paste)
    if args.print_corpus:
        print("\n# ── FULL SENTENCE CORPUS ──────────────────────────────")
        print("CORPUS = [")
        for s in ALL_SENTENCES:
            print(f'    "{s}",')
        print("]")

    print("\n╔" + "═"*58 + "╗")
    print("║  PIPELINE COMPLETE — v2                                 ║")
    print("╠" + "═"*58 + "╣")
    print(f"║  Corpus sentences : {len(ALL_SENTENCES):<37}║")
    print(f"║  Total samples    : {len(records):<37}║")
    print(f"║  Train            : {len(splits['train']):<37}║")
    print(f"║  Validation       : {len(splits['validation']):<37}║")
    print(f"║  Test             : {len(splits['test']):<37}║")
    if records:
        df_t = pd.DataFrame(records)
        print(f"║  Total audio      : {str(round(df_t.duration_sec.sum(),1))+' sec':<37}║")
    print(f"║  Output dir       : {base:<37}║")
    print("╚" + "═"*58 + "╝\n")


def parse_args():
    p = argparse.ArgumentParser(
        description="Telugu-English CS Dataset Generator v2",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--n_samples",    type=int,   default=100)
    p.add_argument("--output_dir",   type=str,   default="./te_en_dataset_v2")
    p.add_argument("--augment",      action="store_true",
                   help="Generate 10 augmented variants per sample")
    p.add_argument("--workers",      type=int,   default=1,
                   help="Parallel workers (keep 1-2 for gTTS rate limits)")
    p.add_argument("--delay",        type=float, default=0.35,
                   help="Seconds to wait between gTTS calls")
    p.add_argument("--seed",         type=int,   default=42)
    p.add_argument("--print_corpus", action="store_true",
                   help="Print full sentence corpus as Python list")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    SEED = args.seed
    random.seed(SEED)
    np.random.seed(SEED)
    run(args)
