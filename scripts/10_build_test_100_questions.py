"""
Build data/eval/test_100_questions.jsonl (80 answerable + 20 unanswerable) by combining
the existing 50 verified questions (data/eval/test_50_questions.jsonl) with 40 newly
authored, verbatim-grounded answerable questions (t41-t80) and 10 new unanswerable
questions (u11-u20).

Validates:
  - Exactly 100 questions (80 answerable, 20 unanswerable)
  - Zero duplicate IDs or duplicate questions
  - Zero invalid gold_chunk_ids against data/index/chunks_index.jsonl
  - Every key_facts group in t41-t80 matches its ground_truth
"""

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXISTING_50 = ROOT / "data" / "eval" / "test_50_questions.jsonl"
CHUNKS_PATH = ROOT / "data" / "index" / "chunks_index.jsonl"
OUT_100 = ROOT / "data" / "eval" / "test_100_questions.jsonl"


NEW_40_ANSWERABLE = [
    # --- COMELEC Resolution No. 11086 (11 new: t41-t51) ---
    {
        "id": "t41",
        "question": "Are foreigners allowed to donate money or help campaign for a Philippine candidate in the 2025 elections?",
        "language": "en",
        "category": "eligibility_prohibition",
        "is_answerable": True,
        "ground_truth": "No. Under COMELEC Resolution No. 11086, SECTION 4, it is unlawful for any foreigner, whether a juridical or natural person, to directly or indirectly aid any candidate, political party, organization or coalition, take part in or influence any election, or contribute or make any expenditure.",
        "key_facts": [["unlawful", "prohibited", "no"], ["foreigner"]],
        "gold_chunk_ids": ["comres11086_SECTION_4"],
    },
    {
        "id": "t42",
        "question": "What environmental guidance does COMELEC give regarding materials used for campaign propaganda?",
        "language": "en",
        "category": "procedural",
        "is_answerable": True,
        "ground_truth": "Under COMELEC Resolution No. 11086, SECTION 7, parties and candidates are encouraged to use recyclable and environment-friendly materials and avoid materials containing hazardous chemicals and substances in producing campaign and election propaganda.",
        "key_facts": [["recyclable", "environment-friendly"], ["hazardous"]],
        "gold_chunk_ids": ["comres11086_SECTION_7"],
    },
    {
        "id": "t43",
        "question": "Which government office handles intellectual property violations committed in election propaganda?",
        "language": "en",
        "category": "procedural",
        "is_answerable": True,
        "ground_truth": "Under COMELEC Resolution No. 11086, SECTION 9, any violations of intellectual property law, rules, and regulations in election propaganda or campaigns shall be referred to the Intellectual Property Office of the Philippines (IPOPHL).",
        "key_facts": [["intellectual property office", "ipophl"]],
        "gold_chunk_ids": ["comres11086_SECTION_9"],
    },
    {
        "id": "t44",
        "question": "If a candidate wants to use a new type of election propaganda not listed in Section 6, where should they file a request for authority?",
        "language": "en",
        "category": "procedural",
        "is_answerable": True,
        "ground_truth": "Under COMELEC Resolution No. 11086, SECTION 10, any person seeking authority to use other forms of election propaganda not covered by Section 6 and not prohibited by law may file a request with the COMELEC En Banc, through the Commission Secretary, describing the propaganda with samples thereof.",
        "key_facts": [["en banc"], ["commission secretary"]],
        "gold_chunk_ids": ["comres11086_SECTION_10"],
    },
    {
        "id": "t45",
        "question": "How many minutes of television and radio advertising airtime is a national candidate allowed per station?",
        "language": "en",
        "category": "numeric",
        "is_answerable": True,
        "ground_truth": "Under COMELEC Resolution No. 11086, SECTION 11(a), candidates and registered political parties for a national elective position are allowed not more than one hundred twenty (120) minutes of television advertisement per station and one hundred eighty (180) minutes of radio advertising per station.",
        "key_facts": [["120", "one hundred twenty"], ["180", "one hundred eighty"]],
        "gold_chunk_ids": ["comres11086_SECTION_11_part1"],
    },
    {
        "id": "t46",
        "question": "Can a television or radio station's franchise be suspended or cancelled during the election period?",
        "language": "en",
        "category": "eligibility_prohibition",
        "is_answerable": True,
        "ground_truth": "No. Under COMELEC Resolution No. 11086, SECTION 14, no franchise or permit to operate a radio or television station shall be granted or issued, suspended, or cancelled during the election period.",
        "key_facts": [["no", "shall not", "not be"], ["franchise"]],
        "gold_chunk_ids": ["comres11086_SECTION_14"],
    },
    {
        "id": "t47",
        "question": "What are 'COMELEC Space' and 'COMELEC Time', and does COMELEC pay for both?",
        "language": "en",
        "category": "procedural",
        "is_answerable": True,
        "ground_truth": "Under COMELEC Resolution No. 11086, SECTION 16, 'COMELEC Space' is print space in at least one (1) national newspaper of general circulation procured by COMELEC through the EID upon payment of just compensation, while 'COMELEC Time' is airtime procured free of charge in at least one (1) major broadcasting station for public information dissemination on election-related concerns.",
        "key_facts": [["just compensation"], ["free of charge"]],
        "gold_chunk_ids": ["comres11086_SECTION_16"],
    },
    {
        "id": "t48",
        "question": "How many headquarters may a national candidate establish, versus a provincial candidate?",
        "language": "en",
        "category": "numeric",
        "is_answerable": True,
        "ground_truth": "Under COMELEC Resolution No. 11086, SECTION 22, a national candidate or party with national constituency may establish one (1) headquarters in each province or highly urbanized city, while a provincial candidate or party with provincial constituency may establish one (1) headquarters in each municipality.",
        "key_facts": [["province or highly urbanized city", "highly urbanized city"], ["municipality"]],
        "gold_chunk_ids": ["comres11086_SECTION_22"],
    },
    {
        "id": "t49",
        "question": "Who pays the cost when COMELEC removes or confiscates prohibited campaign propaganda materials?",
        "language": "en",
        "category": "procedural",
        "is_answerable": True,
        "ground_truth": "Under COMELEC Resolution No. 11086, SECTION 26, prohibited election propaganda shall be stopped, confiscated, removed, or taken down by COMELEC representatives at the expense of the candidate or political party for whose apparent benefit the materials were produced, displayed, or disseminated.",
        "key_facts": [["at the expense of", "expense of the candidate"]],
        "gold_chunk_ids": ["comres11086_SECTION_26"],
    },
    {
        "id": "t50",
        "question": "What details must be published alongside an election survey released to the public?",
        "language": "en",
        "category": "list",
        "is_answerable": True,
        "ground_truth": "Under COMELEC Resolution No. 11086, SECTION 32, a published election survey must include: (a) who commissioned, paid for, or subscribed to it; (b) the polling firm or person who conducted it; (c) the survey period, methodology, number of respondents, areas, and specific questions asked; (d) the margin of error; (e) question-specific margins of error if greater; and (f) a mailing address.",
        "key_facts": [["margin of error"], ["methodology"], ["commissioned", "paid for"]],
        "gold_chunk_ids": ["comres11086_SECTION_32"],
    },
    {
        "id": "t51",
        "question": "Ilang araw ang mayroon ang lokal na awtoridad para aksyunan ang aplikasyon ng permit para sa political rally, at ano ang mangyayari kung walang aksyon?",
        "language": "tl",
        "category": "date_deadline",
        "is_answerable": True,
        "ground_truth": "Ayon sa COMELEC Resolution No. 11086, SECTION 35, dapat aksyunan nang nakasulat ng lokal na awtoridad ang aplikasyon ng permit sa loob ng tatlong (3) araw mula sa paghahain; kapag hindi naaksyunan sa loob ng 3 araw, ito ay ituturing na aprubado (deemed approved).",
        "key_facts": [["3 days", "three (3) days", "tatlong (3) araw", "3 araw", "tatlong araw"], ["deemed approved", "aprubado"]],
        "gold_chunk_ids": ["comres11086_SECTION_35"],
    },
    # --- COMELEC Resolution No. 11076 Main Body (12 new: t52-t63) ---
    {
        "id": "t52",
        "question": "Where must Electoral Board meetings be held and how does the Board decide questions that arise?",
        "language": "en",
        "category": "procedural",
        "is_answerable": True,
        "ground_truth": "Under COMELEC Resolution No. 11076, SEC. 5, meetings of the Electoral Board must be public and held only in the polling place authorized by the Commission, and the EB acts through its Chairperson to decide all questions by majority vote without delay.",
        "key_facts": [["public"], ["majority vote"]],
        "gold_chunk_ids": ["comres11076_ARTICLE_II_SEC_5"],
    },
    {
        "id": "t53",
        "question": "Puwede bang sumali sa partisan political activity ang isang miyembro ng Electoral Board?",
        "language": "tl",
        "category": "eligibility_prohibition",
        "is_answerable": True,
        "ground_truth": "Hindi. Ayon sa COMELEC Resolution No. 11076, SEC. 6, walang miyembro ng EB o SEB ang maaaring makisali sa anumang partisan political activity o makilahok sa halalan, maliban sa pagboto at pagganap ng kanyang tungkulin bilang miyembro.",
        "key_facts": [["hindi", "no", "bawal", "shall not"], ["vote", "pagboto"]],
        "gold_chunk_ids": ["comres11076_ARTICLE_II_SEC_6"],
    },
    {
        "id": "t54",
        "question": "When can a member of the Electoral Board be relieved or substituted?",
        "language": "en",
        "category": "eligibility_prohibition",
        "is_answerable": True,
        "ground_truth": "Under COMELEC Resolution No. 11076, SEC. 9, members of the Electoral Board shall not be relieved or substituted unless otherwise disqualified.",
        "key_facts": [["disqualified"]],
        "gold_chunk_ids": ["comres11076_ARTICLE_II_SEC_9"],
    },
    {
        "id": "t55",
        "question": "When must DESO Technical Support Staff report to their assigned voting center and how long must they stay?",
        "language": "en",
        "category": "procedural",
        "is_answerable": True,
        "ground_truth": "Under COMELEC Resolution No. 11076, SEC. 12, DESO Technical Support Staff must report during the scheduled Final Testing and Sealing (FTS) and on Election Day at their assigned voting center, and remain there for the entire duration of the FTS and on Election Day until all activities are concluded.",
        "key_facts": [["fts", "final testing and sealing"], ["election day"], ["concluded"]],
        "gold_chunk_ids": ["comres11076_ARTICLE_II_SEC_12"],
    },
    {
        "id": "t56",
        "question": "Ano ang mga kwalipikasyon para maging watcher sa isang polling place?",
        "language": "tl",
        "category": "eligibility_prohibition",
        "is_answerable": True,
        "ground_truth": "Ayon sa COMELEC Resolution No. 11076, SEC. 15, ang watcher ay dapat: (a) rehistradong botante ng lungsod o munisipalidad kung saan siya nakatalaga, (b) may mabuting moralidad (of good moral character), (c) marunong bumasa at sumulat ng Filipino, English, o lokal na diyalekto, at (d) walang hatol sa election offense o ibang krimen at hindi kamag-anak sa loob ng 4th civil degree.",
        "key_facts": [["registered voter", "rehistradong botante"], ["good moral", "mabuting moral"], ["fourth", "4th"]],
        "gold_chunk_ids": ["comres11076_ARTICLE_III_SEC_15"],
    },
    {
        "id": "t57",
        "question": "What COMELEC Election Form code is used for the Minutes of Final Testing and Sealing, Voting, Counting, and Transmission of Votes?",
        "language": "en",
        "category": "numeric",
        "is_answerable": True,
        "ground_truth": "Under COMELEC Resolution No. 11076, SEC. 20, the Electoral Board records required acts and data in the Minutes using CEF No. A11.",
        "key_facts": [["a11"]],
        "gold_chunk_ids": ["comres11076_ARTICLE_IV_SEC_20"],
    },
    {
        "id": "t58",
        "question": "How should voters arrange themselves inside the holding area of a polling place?",
        "language": "en",
        "category": "procedural",
        "is_answerable": True,
        "ground_truth": "Under COMELEC Resolution No. 11076, SEC. 35, voters waiting in the holding area shall sit and arrange themselves on a first-come, first-served basis so they vote according to the sequence of their arrival.",
        "key_facts": [["first-come, first-served", "first come, first served", "sequence of their arrival"]],
        "gold_chunk_ids": ["comres11076_ARTICLE_VI_SEC_35"],
    },
    {
        "id": "t59",
        "question": "If a person with disability is not tagged as PWD in the EDCVL, can they still vote with an assistor?",
        "language": "en",
        "category": "eligibility_prohibition",
        "is_answerable": True,
        "ground_truth": "Yes. Under COMELEC Resolution No. 11076, SEC. 37, even if a voter is not indicated as a person with disability in the EDCVL, they may still vote as a PWD with an assistor when the disability is readily apparent.",
        "key_facts": [["readily apparent"]],
        "gold_chunk_ids": ["comres11076_ARTICLE_VI_SEC_37"],
    },
    {
        "id": "t60",
        "question": "Saan dapat nakalagay ang Accessible Polling Place (APP) sa isang voting center?",
        "language": "tl",
        "category": "procedural",
        "is_answerable": True,
        "ground_truth": "Ayon sa COMELEC Resolution No. 11076, SEC. 38, ang Accessible Polling Place ay dapat nasa ground floor ng voting center, mas mainam kung malapit sa entrance ng gusali, walang physical barriers, at may mga kinakailangang assistive devices.",
        "key_facts": [["ground floor"], ["entrance"], ["barrier"]],
        "gold_chunk_ids": ["comres11076_ARTICLE_VI_SEC_38"],
    },
    {
        "id": "t61",
        "question": "What are the four ACM rejection messages, and how many orientations may a voter try for a Misread Ballot?",
        "language": "en",
        "category": "procedural",
        "is_answerable": True,
        "ground_truth": "Under COMELEC Resolution No. 11076, SEC. 46, the four ACM rejection messages are (a) Misread Ballot, (b) Previously Read Ballot, (c) Invalid Ballot, and (d) Fake Ballot. For a Misread Ballot, the EB allows the voter to re-feed the ballot in four (4) different orientations.",
        "key_facts": [["misread"], ["previously read"], ["invalid"], ["fake"], ["four (4)", "4 different orientations", "four different orientations", "4 orientations"]],
        "gold_chunk_ids": ["comres11076_ARTICLE_VIII_SEC_46"],
    },
    {
        "id": "t62",
        "question": "What happens to a ballot that is still rejected by the ACM after re-feeding?",
        "language": "en",
        "category": "procedural",
        "is_answerable": True,
        "ground_truth": "Under COMELEC Resolution No. 11076, SEC. 46, if the ballot is still rejected, the voter returns it to the Chairperson, who distinctly marks the back as 'REJECTED', requires all EB members to sign at the back, and places it inside the Envelope for Rejected Ballots.",
        "key_facts": [["rejected"], ["sign"], ["envelope for rejected ballots"]],
        "gold_chunk_ids": ["comres11076_ARTICLE_VIII_SEC_46"],
    },
    {
        "id": "t63",
        "question": "How must the Electoral Board dispose of unused official ballots after voting closes, and what CEF form envelope is used?",
        "language": "en",
        "category": "procedural",
        "is_answerable": True,
        "ground_truth": "Under COMELEC Resolution No. 11076, SEC. 95, the Chairperson records the quantity of unused ballots in the Minutes, tears them in half lengthwise, places one half in an Envelope (CEF No. A16) submitted to the Election Officer for safekeeping, and places the other half in another CEF No. A16 envelope deposited inside the ballot box.",
        "key_facts": [["lengthwise", "in half"], ["a16"], ["ballot box"]],
        "gold_chunk_ids": ["comres11076_ARTICLE_XII_SEC_95"],
    },
    # --- COMELEC Resolution No. 11076 Annexes & C.E. Forms (7 new: t64-t70) ---
    {
        "id": "t64",
        "question": "What is the official Tagalog title of Annex D in COMELEC Resolution No. 11076, and who uses it?",
        "language": "en",
        "category": "procedural",
        "is_answerable": True,
        "ground_truth": "Under COMELEC Resolution No. 11076, ANNEX D / D-1, the official Tagalog title is 'Gawad ng Kapahintulutan/Pagpapaubaya' (Waiver and Authorization Form), signed by a voter authorizing PPP/S-PPP Support Staff.",
        "key_facts": [["gawad ng kapahintulutan"], ["ppp"]],
        "gold_chunk_ids": ["comres11076_ANNEX_D_D_1_part1"],
    },
    {
        "id": "t65",
        "question": "What is C.E. Form A35 used for, and how many copies must the Electoral Board prepare?",
        "language": "en",
        "category": "numeric",
        "is_answerable": True,
        "ground_truth": "Under COMELEC Resolution No. 11076, C.E. Form A35 is the Certificate of Challenge/Protest and Decision of the Electoral Board, and it must be prepared in four (4) copies.",
        "key_facts": [["certificate of challenge", "challenge/protest"], ["four (4)", "4 copies", "four copies"]],
        "gold_chunk_ids": ["comres11076_C_E_Form_A35"],
    },
    {
        "id": "t66",
        "question": "To whom are the four copies of C.E. Form A35 distributed?",
        "language": "en",
        "category": "list",
        "is_answerable": True,
        "ground_truth": "Under COMELEC Resolution No. 11076, C.E. Form A35, the First copy goes to the member of the Board, the Second copy to the individual against whom the challenge or protest is made, the Third copy to the voter or watcher making the challenge or protest, and the Fourth copy is retained by the Board.",
        "key_facts": [["first copy"], ["second copy"], ["third copy"], ["fourth copy"]],
        "gold_chunk_ids": ["comres11076_C_E_Form_A35"],
    },
    {
        "id": "t67",
        "question": "How many copies of C.E. Form A39 (Oath of Voter Challenged for Illegal Acts) must be prepared, and where does each copy go?",
        "language": "en",
        "category": "numeric",
        "is_answerable": True,
        "ground_truth": "Under COMELEC Resolution No. 11076, C.E. Form A39 must be prepared in two (2) copies: attach one (1) copy to the Minutes of Testing and Sealing of ACM, Voting, Counting and Transmission of Votes, and give one (1) copy to the challenged voter or affiant.",
        "key_facts": [["two (2)", "2 copies", "two copies"], ["minutes"], ["challenged voter", "affiant"]],
        "gold_chunk_ids": ["comres11076_C_E_Form_A39"],
    },
    {
        "id": "t68",
        "question": "Ilang kopya ng C.E. Form A40 (Oath to Identify a Challenged Voter) ang kailangang ihanda at saan napupunta ang bawat kopya?",
        "language": "tl",
        "category": "numeric",
        "is_answerable": True,
        "ground_truth": "Ayon sa COMELEC Resolution No. 11076, C.E. Form A40, kailangang maghanda ng dalawang (2) kopya: ikabit ang isang (1) kopya sa Minutes (para ilagay sa ballot box) at ibigay ang kabilang kopya sa taong nagsampa ng challenge.",
        "key_facts": [["two (2)", "2 copies", "dalawang (2)", "dalawang kopya", "2 kopya"], ["minutes"], ["ballot box"]],
        "gold_chunk_ids": ["comres11076_C_E_Form_A40"],
    },
    {
        "id": "t69",
        "question": "What is Annex A of COMELEC Resolution No. 11076 addressed to, and what Electoral Board vote is required to issue it?",
        "language": "en",
        "category": "procedural",
        "is_answerable": True,
        "ground_truth": "Under COMELEC Resolution No. 11076, ANNEX A is a written request addressed to the PNP Provincial/City Director (thru the PNP Officer-on-Duty) issued pursuant to Section 2(f), Article II by unanimous vote of the Electoral Board.",
        "key_facts": [["pnp"], ["unanimous"]],
        "gold_chunk_ids": ["comres11076_ANNEX_A"],
    },
    {
        "id": "t70",
        "question": "Which Annex in COMELEC Resolution No. 11076 lists the election forms, documents, and supplies for PPP and S-PPP from the City/Municipal Treasurer?",
        "language": "en",
        "category": "procedural",
        "is_answerable": True,
        "ground_truth": "Under COMELEC Resolution No. 11076, ANNEX E lists the Election Forms, Documents and Supplies for the PPP and S-PPP from the City/Municipal Treasurer.",
        "key_facts": [["annex e"]],
        "gold_chunk_ids": ["comres11076_ANNEX_E_part1"],
    },
    # --- 1987 Philippine Constitution (10 new: t71-t80) ---
    {
        "id": "t71",
        "question": "What does Article II, Section 1 of the 1987 Constitution state about sovereignty and the form of the Philippine State?",
        "language": "en",
        "category": "constitution",
        "is_answerable": True,
        "ground_truth": "Under Article II, Section 1 of the 1987 Constitution, the Philippines is a democratic and republican State, and sovereignty resides in the people and all government authority emanates from them.",
        "key_facts": [["democratic and republican"], ["sovereignty resides in the people"]],
        "gold_chunk_ids": ["const1987_II_Sec_1"],
    },
    {
        "id": "t72",
        "question": "What fundamental rights are guaranteed under Article III, Section 1 of the 1987 Constitution?",
        "language": "en",
        "category": "constitution",
        "is_answerable": True,
        "ground_truth": "Under Article III, Section 1 of the 1987 Constitution, no person shall be deprived of life, liberty, or property without due process of law, nor shall any person be denied the equal protection of the laws.",
        "key_facts": [["due process"], ["equal protection"]],
        "gold_chunk_ids": ["const1987_III_Sec_1"],
    },
    {
        "id": "t73",
        "question": "What freedoms are protected by Article III, Section 4 of the 1987 Constitution?",
        "language": "en",
        "category": "constitution",
        "is_answerable": True,
        "ground_truth": "Under Article III, Section 4 of the 1987 Constitution, no law shall be passed abridging the freedom of speech, of expression, or of the press, or the right of the people peaceably to assemble and petition the government for redress of grievances.",
        "key_facts": [["freedom of speech"], ["press"], ["peaceably to assemble", "assemble"]],
        "gold_chunk_ids": ["const1987_III_Sec_4"],
    },
    {
        "id": "t74",
        "question": "What voting systems does Article V, Section 2 of the 1987 Constitution mandate Congress to provide?",
        "language": "en",
        "category": "constitution",
        "is_answerable": True,
        "ground_truth": "Under Article V, Section 2 of the 1987 Constitution, Congress shall provide a system for securing the secrecy and sanctity of the ballot, a system for absentee voting by qualified Filipinos abroad, and a procedure for the disabled and the illiterates to vote without the assistance of other persons.",
        "key_facts": [["secrecy and sanctity", "secrecy"], ["absentee voting"], ["disabled", "illiterates"]],
        "gold_chunk_ids": ["const1987_V_Sec_2"],
    },
    {
        "id": "t75",
        "question": "How long is a Senator's term of office and how many consecutive terms may a Senator serve?",
        "language": "en",
        "category": "constitution",
        "is_answerable": True,
        "ground_truth": "Under Article VI, Section 4 of the 1987 Constitution, a Senator's term of office is six (6) years, and no Senator shall serve for more than two (2) consecutive terms.",
        "key_facts": [["six years", "6 years", "six (6) years"], ["two consecutive", "2 consecutive", "two (2) consecutive"]],
        "gold_chunk_ids": ["const1987_VI_Sec_4"],
    },
    {
        "id": "t76",
        "question": "Ilang taon dapat ang edad at gaano katagal na residente ang isang kandidato para sa House of Representatives?",
        "language": "tl",
        "category": "constitution",
        "is_answerable": True,
        "ground_truth": "Ayon sa 1987 Constitution, Article VI, Section 6, ang kandidato para sa House of Representatives ay dapat natural-born citizen, hindi bababa sa dalawampu't limang (25) taong gulang sa araw ng halalan, marunong bumasa at sumulat, at (maliban sa party-list) rehistradong botante at residente ng distrito nang hindi bababa sa isang (1) taon bago ang halalan.",
        "key_facts": [["25", "twenty-five", "dalawampu't lima"], ["one year", "1 year", "isang taon", "isang (1) taon"]],
        "gold_chunk_ids": ["const1987_VI_Sec_6"],
    },
    {
        "id": "t77",
        "question": "Can the Vice-President be appointed as a Member of the Cabinet, and does it require confirmation?",
        "language": "en",
        "category": "constitution",
        "is_answerable": True,
        "ground_truth": "Yes. Under Article VII, Section 3 of the 1987 Constitution, the Vice-President may be appointed as a Member of the Cabinet, and such appointment requires no confirmation.",
        "key_facts": [["cabinet"], ["no confirmation", "without confirmation"]],
        "gold_chunk_ids": ["const1987_VII_Sec_3"],
    },
    {
        "id": "t78",
        "question": "Can the President grant pardon or amnesty for an election offense without COMELEC's approval?",
        "language": "en",
        "category": "constitution",
        "is_answerable": True,
        "ground_truth": "No. Under Article IX-C, Section 5 of the 1987 Constitution, no pardon, amnesty, parole, or suspension of sentence for violation of election laws, rules, and regulations shall be granted by the President without the favorable recommendation of the Commission on Elections.",
        "key_facts": [["favorable recommendation"]],
        "gold_chunk_ids": ["const1987_IX_Sec_5_3"],
    },
    {
        "id": "t79",
        "question": "Ilang taon ang termino ng mga lokal na opisyal (maliban sa barangay) at hanggang ilang sunod-sunod na termino sila puwedeng manungkulan?",
        "language": "tl",
        "category": "constitution",
        "is_answerable": True,
        "ground_truth": "Ayon sa 1987 Constitution, Article X, Section 8, ang termino ng mga halal na lokal na opisyal (maliban sa opisyal ng barangay) ay tatlong (3) taon at hindi sila maaaring manungkulan nang higit sa tatlong (3) sunod-sunod na termino.",
        "key_facts": [["three years", "3 years", "tatlong taon", "tatlong (3) taon", "3 taon"], ["three consecutive", "3 consecutive", "tatlong sunod", "tatlong (3) sunod", "3 sunod"]],
        "gold_chunk_ids": ["const1987_X_Sec_8"],
    },
    {
        "id": "t80",
        "question": "Which public officers may be removed from office by impeachment under Article XI, Section 2 of the 1987 Constitution?",
        "language": "en",
        "category": "constitution",
        "is_answerable": True,
        "ground_truth": "Under Article XI, Section 2 of the 1987 Constitution, the President, the Vice-President, the Members of the Supreme Court, the Members of the Constitutional Commissions, and the Ombudsman may be removed from office on impeachment for, and conviction of, culpable violation of the Constitution, treason, bribery, graft and corruption, other high crimes, or betrayal of public trust.",
        "key_facts": [["president"], ["supreme court"], ["constitutional commissions"], ["ombudsman"]],
        "gold_chunk_ids": ["const1987_XI_Sec_2"],
    },
]

NEW_10_UNANSWERABLE = [
    {
        "id": "u11",
        "question": "Who are the official candidates running for Senator in the May 2025 Philippine elections?",
        "language": "en",
        "category": "unanswerable_out_of_scope",
        "is_answerable": False,
        "ground_truth": "ABSTAIN: The official list of candidates is not included in the 1987 Constitution or COMELEC Resolutions No. 11076 and No. 11086.",
        "key_facts": [],
        "gold_chunk_ids": [],
    },
    {
        "id": "u12",
        "question": "What is my exact clustered precinct number if I live in Barangay Commonwealth, Quezon City?",
        "language": "en",
        "category": "unanswerable_out_of_scope",
        "is_answerable": False,
        "ground_truth": "ABSTAIN: Individual voter precinct assignments and barangay-level precinct directories are not in the knowledge base.",
        "key_facts": [],
        "gold_chunk_ids": [],
    },
    {
        "id": "u13",
        "question": "How much did COMELEC pay Miru Systems for the 2025 automated counting machine contract?",
        "language": "en",
        "category": "unanswerable_out_of_scope",
        "is_answerable": False,
        "ground_truth": "ABSTAIN: Procurement contracts and vendor pricing for automated counting machines are not stated in the knowledge base.",
        "key_facts": [],
        "gold_chunk_ids": [],
    },
    {
        "id": "u14",
        "question": "What are the voter ID requirements for voting in the 2026 US midterm elections?",
        "language": "en",
        "category": "unanswerable_off_domain",
        "is_answerable": False,
        "ground_truth": "ABSTAIN: Foreign (US) election rules are completely outside the Philippine election law knowledge base.",
        "key_facts": [],
        "gold_chunk_ids": [],
    },
    {
        "id": "u15",
        "question": "Kailan ang huling araw ng paghahain ng Certificate of Candidacy (COC) para sa 2028 Presidential Elections?",
        "language": "tl",
        "category": "unanswerable_temporal",
        "is_answerable": False,
        "ground_truth": "ABSTAIN: Walang nakasaad na iskedyul ng COC filing para sa 2028 Presidential Elections; sakop lamang ng mga dokumento ang 12 May 2025 elections.",
        "key_facts": [],
        "gold_chunk_ids": [],
    },
    {
        "id": "u16",
        "question": "How do I renew my Philippine driver's license online through the LTO portal?",
        "language": "en",
        "category": "unanswerable_off_domain",
        "is_answerable": False,
        "ground_truth": "ABSTAIN: Off-domain; LTO driver's license renewal is unrelated to Philippine election law.",
        "key_facts": [],
        "gold_chunk_ids": [],
    },
    {
        "id": "u17",
        "question": "What was the official national voter turnout percentage in the May 2022 Philippine presidential election?",
        "language": "en",
        "category": "unanswerable_temporal",
        "is_answerable": False,
        "ground_truth": "ABSTAIN: Historical 2022 voter turnout statistics are not contained in the 1987 Constitution or COMELEC Resolutions No. 11076 and No. 11086.",
        "key_facts": [],
        "gold_chunk_ids": [],
    },
    {
        "id": "u18",
        "question": "Magkano ang sahod ng mga pulis na nakabantay sa labas ng voting center sa araw ng eleksyon?",
        "language": "tl",
        "category": "unanswerable_false_specificity",
        "is_answerable": False,
        "ground_truth": "ABSTAIN: Ang honoraria sa Res. 11076 SEC. 13 ay para sa Electoral Board at support staff lamang; walang nakasaad na sahod o honorarium ng PNP officers sa knowledge base.",
        "key_facts": [],
        "gold_chunk_ids": [],
    },
    {
        "id": "u19",
        "question": "Can I cast my ballot using a mobile voting app on my smartphone in the May 2025 local elections in Manila?",
        "language": "en",
        "category": "unanswerable_false_premise",
        "is_answerable": False,
        "ground_truth": "ABSTAIN: No smartphone mobile voting app for domestic local elections is provided or governed by the knowledge base.",
        "key_facts": [],
        "gold_chunk_ids": [],
    },
    {
        "id": "u20",
        "question": "What is the exact peso fine imposed by the Supreme Court for failing to file a SOCE in 2025?",
        "language": "en",
        "category": "unanswerable_out_of_scope",
        "is_answerable": False,
        "ground_truth": "ABSTAIN: SOCE administrative fine schedules are governed by separate COMELEC campaign finance resolutions not included in the knowledge base.",
        "key_facts": [],
        "gold_chunk_ids": [],
    },
]


def main() -> None:
    existing = [json.loads(l) for l in EXISTING_50.read_text(encoding="utf-8").splitlines() if l.strip()]
    ex_ans = [q for q in existing if q["is_answerable"]]
    ex_unans = [q for q in existing if not q["is_answerable"]]
    assert len(ex_ans) == 40 and len(ex_unans) == 10

    all_100 = ex_ans + NEW_40_ANSWERABLE + ex_unans + NEW_10_UNANSWERABLE
    assert len(all_100) == 100

    valid_chunks = {json.loads(l)["chunk_id"] for l in CHUNKS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()}
    ids = [q["id"] for q in all_100]
    qs_norm = [q["question"].strip().lower() for q in all_100]
    assert len(set(ids)) == 100, "Duplicate question IDs!"
    assert len(set(qs_norm)) == 100, "Duplicate question texts!"

    invalid_cids = [(q["id"], cid) for q in all_100 for cid in q["gold_chunk_ids"] if cid not in valid_chunks]
    assert not invalid_cids, f"Invalid gold_chunk_ids: {invalid_cids}"

    # Verify every new answerable question's key_facts match its ground_truth
    for q in NEW_40_ANSWERABLE:
        gt_low = q["ground_truth"].lower()
        for grp in q["key_facts"]:
            assert any(alias.lower() in gt_low for alias in grp), (
                f"key_fact {grp} not found in ground_truth for {q['id']}: {q['ground_truth']}"
            )

    with OUT_100.open("w", encoding="utf-8") as f:
        for q in all_100:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")

    print(f"[OK] Wrote {len(all_100)} verified questions -> {OUT_100}")
    print("is_answerable:", Counter(q["is_answerable"] for q in all_100))
    print("language:", Counter(q["language"] for q in all_100))
    print("category:", Counter(q["category"] for q in all_100))


if __name__ == "__main__":
    main()
