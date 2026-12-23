"""
Verdict frames and domain words for synthetic summaries.

Frame syntax:
  [a|b|c]    pick one option at random (options may contain slots)
  {slot}     filled from the summary context; a capitalized slot name ({Subj}, {Negs}) capitalizes the value

Slots:
  {subj} / {Subj}    "this taqueria", "this blender", ...        {at_subj}   "at this taqueria" / "with this blender"
  {kind}             venue or product noun                       {negs} / {poss}   joined noun phrases
  {pos1}             first positive noun phrase                  {people} / {People} / {person}
  {experience} {try} {try_obj} {return} {try_noun}               domain-specific verbs and nouns
Frames avoid putting a verb right after {poss}/{pos1}/{negs} so singular and plural phrases both read correctly.
"""

DOMAIN_WORDS = {
    "restaurant": dict(
        people=["diners", "guests", "customers", "visitors", "patrons", "regulars", "locals"],
        person=["diner", "guest", "customer", "visitor", "regular"],
        experience=["visit", "meal", "outing", "stop"],
        try_=["visit", "stop by", "eat here", "dine here", "go"],
        try_obj=["visit", "try", "check out", "stop by"],
        return_=["return", "come back", "go back", "make a return trip"],
        try_noun=["visit", "try", "look"],
    ),
    "product": dict(
        people=["buyers", "owners", "shoppers", "customers", "users", "purchasers"],
        person=["buyer", "owner", "shopper", "customer", "user"],
        experience=["purchase", "buy", "choice"],
        try_=["buy it", "purchase it", "order it", "pick one up"],
        try_obj=["buy", "try", "pick up", "choose"],
        return_=["buy again", "repurchase", "order another", "buy another"],
        try_noun=["try", "look", "purchase"],
    ),
}

# ----------------------------------------------------------------------------- negative examples
HARSH = [
    "[Avoid|Skip|Steer clear of] {subj}: {negs} [make|turn] [every|each|nearly every] {experience} [a frustrating one|an ordeal|a gamble].",
    "{Subj} [fails|falls short] on the basics, with {negs} [souring|ruining|undermining] [nearly every|almost every|most any] {experience}.",
    "Few {people} [leave|walk away|come away] [happy|satisfied|impressed], [as|since] {negs} [define|dominate|overshadow] the experience {at_subj}.",
    "[Plagued|Dogged|Weighed down|Hobbled] by {negs}, {subj} [is hard to recommend|earns little goodwill|is one to avoid].",
    "{Negs} [add up to|amount to|make for] [a deeply disappointing|a thoroughly frustrating|an unpleasant|a dispiriting] {experience} {at_subj}.",
    "With {negs}, {subj} [leaves|sends] [most|many] {people} [regretting the {experience}|wishing they had gone elsewhere|with little reason to {return}].",
    "{Subj} [disappoints|underwhelms|lets people down] [on almost every level|across the board|in most respects]; {negs} [come up again and again|are recurring themes|are the most common complaints].",
    "[Recurring|Persistent|Repeated] [complaints about|reports of|grumbles about] {negs} make {subj} [a poor choice|a risky bet|easy to pass on].",
    "[Between|Thanks to|Given] {negs}, {subj} [falls well short of expectations|is not worth the trouble|struggles to justify itself].",
    "{Subj} [struggles badly|has serious problems|has real issues], [chiefly|most notably|above all] {negs}.",
    "[Sadly|Unfortunately|Regrettably], {subj} [is defined by|has become known for] {negs} [rather than|more than] anything worth [praising|celebrating|coming back for].",
    "{Negs} [leave|give] {subj} [with a poor reputation|struggling to win {people} over|with few defenders].",
    "[A frustrating|A deeply disappointing|An underwhelming|A dispiriting] {kind} where {negs} [are the norm|are the rule rather than the exception|keep {people} away].",
    "[Hard to recommend|Difficult to recommend|Not worth the risk]: {subj} [suffers from|is marred by|is let down by] {negs}.",
    "{People} [repeatedly|consistently|routinely] [describe|point to|report] {negs}, [making|leaving] {subj} [one to avoid|a letdown|a real disappointment].",
    "What [should be|could be] a [simple|straightforward|reliable] {experience} [turns into|becomes] a [chore|headache|letdown] {at_subj}, [owing to|because of|due to] {negs}.",
    "{Subj} [simply doesn't deliver|misses the mark|comes up short]: [expect|be ready for|prepare for] {negs}.",
    "[Disappointing|Underwhelming|Frustrating] [from start to finish|at nearly every turn|more often than not], {subj} is [marred|dragged down|sunk] by {negs}.",
    "{Negs} [overshadow|outweigh|drown out] [anything|whatever] {subj} [gets right|does well|has to offer].",
    "[There is little to like about|It is hard to find much to like about|Few {people} have much good to say about] {subj}, where {negs} [are common complaints|keep surfacing|dominate the feedback].",
    "[The verdict from|Feedback from|The consensus among] {people} is [clear|blunt|harsh]: {negs} make {subj} [not worth it|a poor bet|easy to pass on].",
    "{Subj} [earns|gets|draws] [poor marks|low marks|a thumbs-down|harsh criticism] [for|over] {negs}.",
    "[Expect|Brace for|Be prepared for] {negs} [if you {try}|should you {try}|{at_subj}]; [most|many] {people} [won't|don't] [{return}|bother again].",
    "[In short|Overall|All told], {subj} [disappoints|is a letdown|falls flat], [with|thanks to|owing to] {negs}.",
    "{Negs} [sum up|capture|define] {subj}, and [few|not many] {people} [are eager to|plan to] {return}.",
    "Neither reliable nor enjoyable, {subj} [is hampered by|struggles with|is weighed down by] {negs}.",
    "[Any|Whatever] appeal {subj} [might have|could have] is [lost to|undone by|buried under] {negs}.",
    "{Subj} [is a letdown|is a disappointment|frustrates] for [most|many|the majority of] {people}, [mainly|largely|chiefly] [because of|due to] {negs}.",
    "[Too many|A string of|Far too many] {people} [report|describe|run into] {negs} for {subj} to [earn a recommendation|be worth a {try_noun}|deserve another chance].",
    "[It's difficult to|It's tough to|There's no good reason to] [recommend|endorse|justify] {subj} when {negs} [are this common|keep coming up|are so widely reported].",
    "{Subj} [has a|carries a] [rough|poor|shaky] reputation, [built on|rooted in|earned through] {negs}.",
    "[Look elsewhere|Shop around first|Consider other options]: {subj} is [undermined|let down|marred] by {negs}.",
]

HARSH_WITH_PRO = [
    "[Even with|Despite|For all of] {pos1}, {subj} is [dragged down|undone|held back|sunk] by {negs}.",
    "[Aside from|Apart from|Beyond|Other than] {pos1}, {subj} [has little going for it|offers little to recommend it]: {negs} [dominate|define the experience|are what most {people} remember].",
    "[One bright spot|A rare bright spot|The lone positive] is {pos1}, but {negs} [make|leave] {subj} hard to recommend.",
    "{Subj} has one redeeming [quality|feature|point] in {pos1}, [but|yet] {negs} [sink it|drag it down|outweigh it].",
    "[Though|While|Although] some {people} [mention|appreciate|praise] {pos1}, {negs} [make|keep] {subj} [a poor choice|from earning a recommendation|hard to justify].",
    "{Negs} [far outweigh|easily outweigh|overshadow] {pos1}, [leaving|making] {subj} [a disappointment|a letdown|hard to justify].",
    "[Some|A few] {people} [like|appreciate|point to] {pos1}, [but|yet] {subj} is [dragged down|weighed down|let down] by {negs}.",
    "{Subj} [can point to|does offer|can claim] {pos1}, but that [hardly matters|counts for little|is small comfort] given {negs}.",
    "[A disappointing|An underwhelming|A frustrating] {kind}: {pos1} [can't offset|can't make up for|won't make up for] {negs}.",
    "[Credit goes to|There is credit due for|Points go to] {pos1}, but {negs} [make|leave] {subj} [a poor bet|one to skip|hard to recommend].",
    "[Beyond|Past] {pos1}, {people} [mostly report|largely describe|keep running into] {negs}.",
    "{Subj} [manages|offers] {pos1} [and little else|but not much more]; {negs} [are the bigger story|dominate|are what stands out].",
]

# ----------------------------------------------------------------------------- mixed examples
LEAN_NEG = [
    "{Subj} [has its moments|shows flashes of promise|isn't without merit], [including|notably|such as] {poss}, but {negs} [tip the balance|leave the stronger impression|weigh more heavily].",
    "[While|Although|Though] some {people} [appreciate|enjoy|praise] {poss}, {negs} [come up more often|are the more common theme|hold {subj} back].",
    "[Despite|In spite of] {poss}, {subj} [leans toward disappointing|ends up more frustrating than satisfying|falls short more often than not], [mainly|largely] [because of|due to] {negs}.",
    "An uneven {kind}, with {poss} in its favor but {negs} [weighing more heavily|counting for more|tipping the scales].",
    "[There are some reasons to {try_obj} {subj}, like {poss}|{Subj} has some draws, like {poss}], but {negs} [are harder to overlook|tend to outweigh them|come up more often].",
    "[Good in parts|Decent in places|Promising in spots], {subj} is [ultimately|still] [held back|let down|dragged down] by {negs}, [despite|even with] {poss}.",
    "[Most|Many] {people} [find|report] more [to criticize|to complain about] than to praise {at_subj}: {negs} [outweigh|overshadow] {poss}.",
    "{Subj} [can be|is sometimes] [enjoyable|worthwhile|a decent {experience}], [thanks to|with] {poss}, [though|but] {negs} [make it|leave it] [a gamble|hit-or-miss|unreliable] for [most|many] {people}.",
    "{Negs} [take the shine off|undercut|overshadow] {poss}, leaving {subj} [more miss than hit|on the wrong side of average|short of a recommendation].",
    "[There is something to like here|It isn't all bad], [particularly|especially] {poss}, [yet|but] [most|many] {people} [come away|leave] [frustrated|disappointed] [by|with] {negs}.",
    "{Subj} [earns|gets] [some credit|a few points] for {poss}, but [loses more|loses ground|drops points] for {negs}.",
    "[Opinions|Impressions|Reactions] [lean|tilt] negative: {people} [like|value|appreciate] {poss} [but|yet] [keep running into|repeatedly mention|can't overlook] {negs}.",
    "[More frustrating than rewarding|More miss than hit|Uneven at best], {subj} [pairs|combines|mixes] {poss} with {negs}.",
    "[Some|A few] {people} are [won over by|drawn in by|happy with] {poss}, but [more|most] are [put off by|turned away by|frustrated by] {negs}.",
    "[Hit-or-miss|Inconsistent|Uneven], with the misses outweighing the hits: {subj} [offers|has] {poss} but too often [serves up|suffers from|comes with] {negs}.",
    "[Proceed with caution|Approach with tempered expectations|Go in with low expectations]: {subj} [offers|has] {poss}, but {negs} are [more common|the bigger theme|hard to ignore].",
    "{Subj} [could be|would be] [a solid pick|worth recommending|much better] [if not for|were it not for|without] {negs}; [as it stands, {poss} can't carry it|as it stands, the good parts only go so far|for now, {poss} can't make up the difference].",
    "[Leaning negative|On the disappointing side], [feedback on|opinions of] {subj} [credits|acknowledges|recognizes] {poss} but [dwells on|centers on|keeps returning to] {negs}.",
    "[For every|For each] {person} [pleased with|happy about] {poss}, [more|several more] are [frustrated by|unhappy about|let down by] {negs}.",
]

BALANCED = [
    "{Subj} [is a genuinely mixed bag|draws split opinions|divides {people}]: {poss} [on the plus side|in its favor], {negs} [on the minus side|against it].",
    "[Opinions are split|{People} are divided|Reactions are split] on {subj}, with some [praising|enjoying|singling out] {poss} and others [frustrated by|put off by|complaining about] {negs}.",
    "{Subj} [has real strengths|does some things well] in {poss}, [but|yet] [also|equally] [real weaknesses|clear weak spots] in {negs}.",
    "[An average|A middle-of-the-road|A so-so|A middling] {kind} [that balances|balancing|that pairs] {poss} [against|with] {negs}.",
    "[Neither great nor terrible|Not bad, not great|Somewhere in the middle], {subj} [offers|delivers] {poss} [alongside|but also] {negs}.",
    "[Expect|You can expect|{People} can expect] {poss} {at_subj}, but [be ready for|be prepared for|also expect] {negs}.",
    "{Subj} [comes with|carries] [trade-offs|a mix of highs and lows|both upsides and downsides]: {poss}, [but also|offset by|balanced against] {negs}.",
    "[For every|For each] {person} who [praises|raves about|enjoys] {poss}, there is another [who complains about|let down by|frustrated by] {negs}.",
    "[Whether|If] {subj} is worth it [depends on|comes down to] [priorities|what matters most|what you value]: it offers {poss} but [struggles with|suffers from|comes with] {negs}.",
    "[A fair|A reasonable|A decent] [option|choice] with [clear|obvious|notable] caveats: {subj} [delivers|offers] {poss}, [though|but] {negs} [are common complaints|come up often|temper the appeal].",
    "{Subj} [earns equal parts praise and criticism|gets as much praise as criticism|splits the room], with {poss} [on one side|admired] and {negs} [on the other|criticized].",
    "[Good and bad in equal measure|Strengths and weaknesses in roughly equal measure|A true split decision]: {subj} [pairs|combines] {poss} with {negs}.",
    "{Subj} [can satisfy|works well for|suits] {people} [who value|looking for|who prioritize] {poss}, [but|though] those [bothered by|sensitive to|who mind] {negs} [may want to look elsewhere|may be disappointed|should temper expectations].",
    "[Mixed|Split|Divided] [feedback|reactions|impressions] [surround|follow] {subj}: [praise for|appreciation of] {poss}, [frustration with|complaints about|criticism of] {negs}.",
    "[On one hand|In its favor], {subj} [offers|has] {poss}; [on the other|against it], {negs} [come up just as often|are equally common|are hard to ignore].",
    "[A coin flip|A toss-up|A gamble] for [most|many] {people}: {subj} [can deliver|sometimes delivers|is capable of] {poss}, but {negs} [are just as likely|are equally likely|show up as often].",
    "{Subj} [lands squarely in the middle|sits right in the middle|is firmly average], [praised for|liked for|appreciated for] {poss} [and|but] [criticized for|faulted for|dinged for] {negs}.",
]

LEAN_POS = [
    "{Subj} is [mostly|largely|generally] [a good {experience}|well liked|a solid choice], [thanks to|with] {poss}, [though|but] {negs} [keep it from being great|hold it back|take some of the shine off].",
    "[Most|Many] {people} [enjoy|like|come away happy with] {subj} for {poss}, [even if|although|though] {negs} [draw|attract] [some|recurring|occasional] [complaints|criticism].",
    "[A solid|A dependable|A likable|A worthwhile] {kind} [with|that offers] {poss}, [held back only by|let down at times by|marred somewhat by] {negs}.",
    "[With|Thanks to] {poss}, {subj} [wins over|pleases|satisfies] [most|the majority of] {people}, [although|though] {negs} [are worth knowing about|remain sore points|are common gripes].",
    "[Worth a {try_noun}|Worth trying|Recommended with caveats]: {subj} [delivers|offers] {poss}, [though|but] [be ready for|watch out for|expect occasional] {negs}.",
    "{Subj} [gets more right than wrong|does more right than wrong|has more hits than misses]; {people} [single out|highlight|praise] {poss}, [while|though] {negs} [are the main gripes|draw some complaints|are the usual complaints].",
    "[Leaning|Tilting] positive, [opinions of|feedback on] {subj} [highlight|center on|praise] {poss}, with {negs} [as the main drawbacks|as recurring complaints|as the chief gripes].",
    "[Overall|On balance|All in all], {subj} [is a good bet|is worth it|satisfies more often than not] for {poss}, [despite|even with] {negs}.",
    "[Despite|In spite of] {negs}, [most|many] {people} [still recommend|still enjoy|remain happy with] {subj} [for|because of] {poss}.",
    "{Subj} [has a lot going for it|is easy to like|earns a lot of goodwill], [chiefly|especially|notably] {poss}; {negs} [are the main trade-offs|are the sticking points|are the price of admission].",
    "[The good|The positives] [outweigh|outnumber] [the bad|the negatives] {at_subj}: {poss} [versus|against] {negs}.",
    "[Mostly positive|Largely favorable|Generally warm] [impressions|feedback|reactions] [credit|praise|reward] {subj} for {poss}, [tempered by|with some pushback on|alongside complaints about] {negs}.",
    "[A good|A pleasant|An enjoyable] {experience} for [most|the majority of] {people}, [thanks to|largely because of] {poss}, [as long as you can live with|provided you can tolerate|if you can overlook] {negs}.",
    "{Subj} [comes recommended|is a reliable pick|is a crowd-pleaser] [for|thanks to] {poss}, [though|but] {negs} [keep it from perfection|are worth noting|hold it back a little].",
    "[Largely|Mostly|Broadly] [satisfying|enjoyable|dependable], {subj} [stands out for|shines with|wins people over with] {poss}, even if {negs} [occasionally get in the way|draw grumbles|aren't ideal].",
    "[If you can look past|Once you get past|Set aside] {negs}, {subj} [is well worth a {try_noun}|has plenty to offer|is a good {experience}], [with|offering] {poss}.",
    "[More hit than miss|More good than bad|On the right side of average], {subj} [offers|delivers] {poss}, [although|though] [some|several|a number of] {people} [mention|flag|point out] {negs}.",
]

# ----------------------------------------------------------------------------- bullet framing
# Optional lead-ins for restaurant bullets (bullets are noun phrases); "" keeps the bullet as written.
PRO_LEADS = ["", "", "", "", "", "Praise for ", "Many compliments on ", "Frequent praise for "]
CON_LEADS = ["", "", "", "", "", "Frequent complaints about ", "Reports of ", "Repeated mentions of ",
             "Several complaints about "]

# Product bullets built from bank noun phrases ({np}), alongside the bank's own pro/con text.
PRODUCT_PRO_FRAMES = ["{Np}", "Offers {np}", "Praised for {np}", "Delivers {np}", "Many owners like {np}",
                      "Stands out for {np}", "Appreciated for {np}"]
PRODUCT_CON_FRAMES = ["{Np}", "Complaints about {np}", "Struggles with {np}", "Reports of {np}",
                      "Recurring issues with {np}", "Some owners note {np}", "Criticized for {np}",
                      "Let down by {np}"]

# ----------------------------------------------------------------------------- positive examples
# Overall-positive verdicts. POSITIVE has no complaint; POSITIVE_WITH_CON names one minor complaint ({negs} is
# a single noun phrase) that some reviews actually raised, framed as small next to the praise.
POSITIVE = [
    "{Subj} [earns|wins|collects] [glowing|warm|enthusiastic] [reviews|praise|feedback] for {poss}.",
    "[A standout|A real gem|A local favorite|A crowd favorite] {kind}: {people} [rave about|keep praising|can't say enough about] {poss}.",
    "[Easy to recommend|Highly recommended|Well worth a {try_noun}], {subj} [delivers|serves up|offers] {poss} [time after time|consistently|reliably].",
    "{People} are [almost unanimous|nearly unanimous|overwhelmingly positive] [in praising|about] {subj}, [citing|pointing to|singling out] {poss}.",
    "[Few|Very few] {people} [leave|walk away|come away] [disappointed|unhappy|unimpressed] {at_subj}, [thanks to|given] {poss}.",
    "With {poss}, {subj} [sets a high bar|is hard to beat|stands out from the crowd].",
    "{Subj} [gets the details right|nails the fundamentals|does the basics exceptionally well], with {poss} [drawing the most praise|winning the most fans|earning the warmest words].",
    "[It is hard to find|There is barely] a [bad word|complaint|negative word] about {subj}; {people} [highlight|love|celebrate] {poss}.",
    "[Consistently|Reliably|Dependably] [excellent|impressive|satisfying], {subj} [shines|excels|impresses] [with|through] {poss}.",
    "[The big draw|What wins {people} over|The main attraction] {at_subj}? {Poss}.",
    "{Subj} [lives up to|exceeds|surpasses] [its reputation|expectations|the hype], [especially|particularly|above all] [for|when it comes to] {poss}.",
    "[A five-star|A near-perfect|An outstanding|An excellent] {experience} for [most|nearly all|the vast majority of] {people}, [built on|anchored by|driven by] {poss}.",
    "[Praise|Compliments|Kind words] [pour in|flow freely|come thick and fast] for {subj}, [mostly|largely|chiefly] [for|about] {poss}.",
    "For {poss}, {subj} is [an easy choice|hard to top|a safe bet|tough to beat].",
    "{Subj} [has earned|enjoys|has built] a [loyal following|devoted fan base|stellar reputation] [on the strength of|thanks to|by delivering] {poss}.",
    "[Top marks|High marks|Rave reviews] go to {subj} for {poss}.",
    "[Hard to fault|Difficult to fault|Nearly flawless], {subj} [impresses with|wins praise for|is admired for] {poss}.",
    "{People} [describe|call] {subj} [a hidden gem|a sure thing|a go-to|a favorite], [praising|crediting|applauding] {poss}.",
    "[The verdict is|The consensus is|The feedback is] [clear|overwhelmingly positive|glowing]: {subj} [delivers|offers|is known for] {poss}.",
    "[Expect|Count on|Look forward to] {poss} {at_subj}, which [explains|accounts for] [the glowing reviews|its loyal following|the near-universal praise].",
    "{Subj} [rarely|seldom] [misses|disappoints|puts a foot wrong]; [most|many] {people} [mention|praise|highlight] {poss}.",
    "[Beloved|Well loved|Widely praised|Warmly regarded] [by|among] {people}, {subj} [is celebrated for|stands out for|is known for] {poss}.",
    "[An easy|A confident|A wholehearted] recommendation: {subj} [brings|offers|delivers] {poss}.",
    "[Satisfied|Happy|Delighted] {people} [single out|point to|praise] {poss}, [making|which makes] {subj} [a reliable favorite|a standout|well worth a {try_noun}].",
    "{Subj} [checks every box|ticks all the boxes|covers all the bases] for [most|nearly all] {people}, [especially|notably] {poss}.",
    "[Quality|Consistency|Care] [shows|comes through] {at_subj}, where {people} [consistently|repeatedly|happily] [praise|mention|highlight] {poss}.",
    "[There is plenty to love|There is a lot to like|There is much to admire] {at_subj}, [starting with|led by|beginning with] {poss}.",
    "{Subj} [is the real deal|is a winner|is a keeper], [with|offering] {poss} [that few rivals match|to spare].",
    "[Glowing|Enthusiastic|Overwhelmingly positive] [reviews|feedback] [paint|give] a [clear|consistent] picture of {subj}: {poss}.",
    "{People} [keep|can't stop] [recommending|praising|talking up] {subj} [for|because of] {poss}.",
    "[Simply put|In short|Put simply], {subj} [is excellent|is a pleasure|is a delight], [offering|with] {poss}.",
    "[Few rivals|Not many competitors] [match|can match|come close to] {subj} [for|on] {pos1}, [a big part of why|which helps explain why] {people} [rate it so highly|recommend it so readily].",
    "[Strong|Excellent|Superb] [across the board|in almost every respect|on nearly every front], {subj} [is praised for|wins people over with|stands out for] {poss}.",
    "[Reliably good|Consistently pleasing|Dependably excellent]: {people} [count on|return for|rely on] {subj} for {poss}.",
]

POSITIVE_WITH_CON = [
    "{Subj} [earns|wins] [strong|warm|near-universal] praise for {poss}; [the only|the main|the one] [real|notable] [gripe|complaint|knock] is {negs}.",
    "[Aside from|Apart from|Other than|Save for] [a few mentions of|some grumbling about|the odd complaint about] {negs}, {subj} [gets|earns] [little but praise|almost nothing but praise|glowing reviews], [especially|notably|largely] for {poss}.",
    "[A small|A minor|An occasional] [quibble about|complaint about|grumble about] {negs} [barely dents|hardly dims|does little to dent] the [strong|warm|enthusiastic] [praise|reception] {subj} [gets|earns] for {poss}.",
    "{Subj} [comes highly recommended|is a clear favorite|is an easy recommendation] for {poss}, with {negs} the [only|lone|single] [sticking point|blemish|knock against it].",
    "{People} [overwhelmingly|largely|almost universally] [praise|celebrate|love] {poss} {at_subj}; [only the occasional|just the odd] [mention of|complaint about] {negs} [tempers|interrupts|breaks up] the praise.",
    "[Nearly flawless|Close to perfect|Excellent in most respects], {subj} [delivers|offers] {poss}, [though|but|even if] [a few|some|the odd] {people} [note|mention|point out] {negs}.",
    "[Mostly|Overwhelmingly|Almost entirely] positive [feedback|reviews|impressions] [praise|credit] {subj} for {poss}, [with|alongside] [a minor|a lone|an occasional] [complaint|grumble|gripe] about {negs}.",
    "{Subj} is [a favorite|a standout|well worth a {try_noun}] for {poss}, [even with|despite] [the occasional|some] [mention of|grumbling about] {negs}.",
    "[The only|The lone|The single] [blemish on|knock against] [an otherwise|a largely|a mostly] [excellent|stellar|glowing] [record|reputation|showing] {at_subj}? {Negs}. [Otherwise|Beyond that|Apart from that], {people} [praise|love|rave about] {poss}.",
    "[Expect|Count on|Look forward to] {poss} {at_subj}; [just|only] [be aware of the odd complaint about|note the occasional mention of|keep in mind some grumbling about|know that a few {people} mention|watch for the odd report of|be ready for the occasional bout of] {negs}.",
    "{Subj} [does nearly everything well|gets almost everything right|rarely disappoints], [from|including] {poss}; the [one|only] [reservation|caveat|knock] [some|a few] {people} [raise|mention] is {negs}.",
    "[Strong|Glowing|Warm] reviews [highlight|celebrate|single out] {poss} {at_subj}, [tempered only slightly by|with only a minor caveat about|marred only slightly by|with little to criticize beyond|with just a small asterisk for] {negs}.",
    "{Subj} [shines with|wins people over with|stands out for] {poss}; the [only|one] [minor|small] [caveat|gripe] is {negs}.",
    "[Well worth a {try_noun}|Highly recommended|A safe bet] for {poss}, [as long as|provided] you [can overlook|don't mind] [an occasional complaint about|a few mentions of|the odd grumble about] {negs}.",
    "[Praise|Enthusiasm|Goodwill] [far outweighs|easily outweighs|dwarfs] [criticism|complaint|grumbling] {at_subj}: {people} [love|value|single out] {poss}, [while|and only] [a few|a handful] [mention|point to|flag] {negs}.",
    "[Very good|Excellent|Thoroughly enjoyable] [overall|on the whole|by most accounts], {subj} [offers|delivers] {poss}; [a minor|a small|an occasional] [drawback|complaint|issue] [is|involves] {negs}.",
]

# Hedged lead-ins for the single con of a positive summary, by how many reviews raised it.
POS_CON_LEADS_ONE = ["A single complaint about ", "One reviewer's gripe about ", "An isolated complaint about ",
                     "A lone report of ", "One mention of ", "A one-off complaint about "]
POS_CON_LEADS_FEW = ["", "", "A few complaints about ", "Occasional grumbles about ", "The odd complaint about ",
                     "Minor gripes about ", "A handful of reports of ", "Some mentions of ", "Sporadic complaints about "]
# Leads that claim frequency, only used when the aspect was mentioned in at least this many reviews.
FREQUENT_WORDS = ("Many ", "Frequent ", "Repeated ", "Several ")
FREQUENT_MIN = 3
