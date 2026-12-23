"""
Varied summary phrasings, overriding the single phrasings in the review banks so summaries don't repeat.

[a|b|c] picks one option. Restaurant phrases may use {item} (a menu item the reviews mentioned for that
aspect). Bullets are noun phrases; np / npp / npn are short noun phrases used inside verdicts.
"""

REST = {
    "taste": dict(
        pro=["[Flavorful|Tasty|Delicious|Well-seasoned|Satisfying] [food|dishes|cooking|meals]",
             "[Standout|Excellent|Memorable|Crowd-pleasing] {item}",
             "[Food|Cooking|Dishes] [packed with|full of|bursting with] flavor",
             "The {item} [earns|wins|draws] [consistent|frequent|widespread] praise",
             "[Genuinely|Reliably|Consistently] [tasty|delicious|good] [food|cooking], [especially|particularly|notably] the {item}",
             "[Great|Excellent|Strong|Bold] flavors [across the menu|in most dishes|throughout the menu]"],
        con=["[Bland|Flavorless|Underseasoned|Lackluster|Insipid] [food|dishes|cooking|meals]",
             "[Disappointing|Underwhelming|Forgettable|Poorly made] {item}",
             "[Food|Dishes|Meals] that [taste|come across as] [cheap|reheated|mass-produced|flat]",
             "[Greasy|Soggy|Dry|Overcooked], [unappetizing|unpleasant|disappointing] [food|dishes|plates]",
             "[Dishes|Food] [lacking|short on|with little] [flavor|seasoning|care]",
             "The {item} [disappoints|underwhelms|falls flat] [for many|for several diners|more often than not]"],
        npp=["[flavorful|tasty|delicious|well-seasoned] [food|dishes|cooking]", "the [standout|excellent|memorable] {item}",
             "[genuinely|reliably|consistently] [tasty|good] [food|cooking]", "[strong|bold|satisfying] flavors"],
        npn=["[bland|flavorless|underseasoned|lackluster|mediocre] [food|dishes|cooking]",
             "the [forgettable|disappointing|underwhelming] {item}", "[greasy|soggy|dry|reheated-tasting] [food|plates|dishes]",
             "[food|dishes] [lacking|short on] [flavor|seasoning]"]),
    "freshness": dict(
        pro=["[Fresh|Quality|High-quality] ingredients", "Food that [tastes|feels] [freshly made|made to order|fresh]",
             "[Consistently|Noticeably|Reliably] fresh {item}", "[Fresh|Crisp] produce and [quality|well-sourced] ingredients"],
        con=["Food that [often|frequently|sometimes] tastes [stale|old|like it sat out]", "[Stale|Old|Day-old|Dried-out] {item}",
             "Ingredients that [aren't always|are not always|are rarely] fresh",
             "[Items|Food|Dishes] left [sitting|out] [too long|under heat lamps|for hours]",
             "[Questionable|Doubtful|Inconsistent] freshness"],
        npp=["fresh ingredients", "[freshly made|made-to-order] food", "[quality|fresh] ingredients"],
        npn=["[stale|old|day-old] food", "[questionable|doubtful] freshness", "food that sits [too long|out for hours]",
             "the [stale|dried-out] {item}"]),
    "temperature": dict(
        # neutral wording: reviews may be about a dish or a drink, so summaries say "orders" / "items" or name the item
        pro=["Orders served [hot|piping hot] and fresh", "[Hot|Piping-hot], fresh orders",
             "Orders [served|that arrive] at the [right|ideal|proper] temperature", "[Steaming|Piping-hot] orders [straight from the kitchen|fresh off the line]",
             "[Properly|Reliably] hot orders", "[Nothing|No complaints about anything] arriving lukewarm"],
        con=["Orders [frequently|often|regularly] served [lukewarm|cold|barely warm]", "[Cold|Lukewarm|Barely warm] {item}",
             "[Lukewarm|Cold|Tepid] orders", "Orders that [arrive|show up|come out] [cold|lukewarm]",
             "[Orders|Hot items] [served|that arrive] [at the wrong temperature|lukewarm|not hot enough]"],
        npp=["[hot|piping-hot], fresh orders", "orders [served|that arrive] at the [right|ideal|proper] temperature",
             "[properly|steaming] hot orders", "orders that [arrive|come out] [hot|piping hot]"],
        npn=["[cold|lukewarm|tepid] orders", "orders that [arrive|come out] [cold|lukewarm]", "the [cold|lukewarm] {item}"]),
    "portions": dict(
        pro=["[Generous|Large|Big|Hearty] [portions|servings]", "[Filling|Hearty|Large] servings, [especially|notably] the {item}",
             "[Portions|Servings] big enough for leftovers", "[Plenty of|Lots of] food for the money",
             "[Nobody|No one] leaving hungry", "[Substantial|Ample|Sizable] plates", "[Portions|Servings] that [easily|could] feed two",
             "A [real|serious] [abundance|amount] of food on every plate", "[Big|Generous] helpings [at a fair price|for the price]"],
        con=["[Small|Skimpy|Stingy|Meager] [portions|servings][| for the price]", "[Shrinking|Smaller] [portions|servings], [notably|especially] the {item}",
             "[Servings|Portions] that [feel|seem] [stingy|small|skimpy]", "[Undersized|Tiny|Disappointing] {item}"],
        npp=["[generous|hearty|large|substantial] [portions|servings]", "[ample|sizable|filling] plates", "[big|generous] helpings"],
        npn=["[small|skimpy|stingy|meager] [portions|servings]", "[shrinking|undersized] portions"]),
    "value": dict(
        pro=["[Fair|Reasonable|Affordable|Wallet-friendly] prices", "[Good|Great|Solid|Strong] value [for money|for the price]",
             "[An affordable|A reasonably priced|A budget-friendly] menu", "Prices that [feel|seem] fair [for the area|for what you get]",
             "[Low|Modest|Friendly] prices for [the quality|what you get]", "[Excellent|Great|Real] bang for the buck",
             "A [cheap|low-cost|wallet-friendly] [meal|night out] that [doesn't skimp|still delivers]", "[Pricing|Prices] that [beat|undercut] [the area|nearby spots]"],
        con=["[High|Steep|Inflated] prices [for the quality|for what you get]", "[An overpriced|A pricey|An expensive] menu",
             "[Poor|Weak|Disappointing] value[| for money]", "[Rising|Climbing|Creeping] prices [with no|without any] [improvement|rise in quality]",
             "[Extra|Surprise|Hidden] charges that add up"],
        npp=["[fair|reasonable|affordable|modest] prices", "[good|solid|strong|excellent] value", "[an affordable|a budget-friendly] menu",
             "[great|real] bang for the buck"],
        npn=["[steep|high|inflated] prices", "[poor|weak] value", "[overpriced|pricey] food"]),
    "friendliness": dict(
        pro=["[Friendly|Welcoming|Warm|Kind|Cheerful] [staff|service|employees]", "[Attentive|Caring|Personable] service",
             "[Helpful|Courteous|Polite], [friendly|welcoming] [staff|employees|team]", "Staff who [remember|recognize|greet] regulars",
             "[A friendly|A welcoming|A warm] [team|crew] [behind the counter|on the floor]"],
        con=["[Rude|Dismissive|Unfriendly|Curt] [staff|employees|service]", "[Inattentive|Absent|Neglectful] [servers|staff]",
             "Staff with [a poor|a bad|an unwelcoming] attitude", "Employees who [seem|appear] [uninterested in helping|indifferent to customers]",
             "[Cold|Unwelcoming|Brusque] [service|treatment] from [staff|employees]"],
        npp=["[friendly|welcoming|warm] [staff|service]", "[attentive|personable] service", "[kind|cheerful] employees"],
        npn=["[rude|dismissive|unfriendly] [staff|service]", "[inattentive|indifferent] [staff|servers]", "[cold|unwelcoming] service"]),
    "speed": dict(
        pro=["[Quick|Fast|Speedy|Prompt] service", "[Fast|Quick] turnaround on orders", "[Efficient|Brisk] service[| even when busy]",
             "[Short|Minimal] waits[| for food]"],
        con=["[Long|Lengthy|Frustrating|Excessive] waits[| for food| for orders]", "[Slow|Sluggish|Painfully slow] [service|kitchen]",
             "[Lengthy|Long] waits even for [simple|small] orders", "Service [slower than|that lags behind|that trails] [other locations|other branches|comparable spots|nearby competitors]",
             "[Delays|Waits] [at the counter|for food] [that drag on|of half an hour or more]"],
        npp=["[quick|fast|speedy|prompt] service", "[fast|quick] turnaround"],
        npn=["[slow|sluggish] service", "[long|lengthy|frustrating] waits", "a [slow|sluggish] kitchen"]),
    "accuracy": dict(
        pro=["[Accurate|Correct] orders", "[Custom|Special] requests [handled correctly|done right]", "Orders that [come out|arrive] right"],
        con=["[Frequently|Often|Routinely] [incorrect|wrong] orders", "[Missing|Forgotten] items in [takeout|to-go] [bags|orders]",
             "[Special|Custom] requests [often|frequently] ignored", "Orders that are [routinely|often|frequently] [wrong or incomplete|incorrect|missing items]",
             "[Mixed-up|Botched] orders"],
        npp=["[accurate|correct] orders"],
        npn=["[botched|wrong|mixed-up] orders", "[missing|forgotten] items", "[frequent|repeated] order mistakes"]),
    "hygiene": dict(
        pro=["[Careful|Safe|Proper] food handling", "[Good|Strong|Visible] hygiene practices"],
        con=["[Poor|Lax|Questionable] [food-handling hygiene|hygiene practices]", "Staff handling food [without gloves|with bare hands]",
             "Hygiene lapses [behind the counter|in the kitchen]", "Hair found in [food|orders]", "[Worrying|Unsanitary] food handling"],
        npp=["[careful|proper] food handling"],
        npn=["[poor|lax|worrying] hygiene", "[careless|unsanitary] food handling", "[hygiene|sanitation] lapses"]),
    "cleanliness": dict(
        pro=["[A clean|A spotless|A tidy], well-kept [dining room|space]", "[Spotless|Clean|Well-kept] restrooms",
             "[Clean|Tidy] tables and floors"],
        con=["[Dirty|Sticky|Grimy] tables and floors", "[Unclean|Dirty|Neglected] restrooms",
             "[A poorly maintained|A messy|A grimy] dining area", "[Overflowing|Piled-up] trash and messy seating"],
        npp=["a [spotless|clean|tidy] [dining room|space]"],
        npn=["[dirty|sticky|grimy] tables", "[grimy|dirty|neglected] restrooms", "a [neglected|messy] dining room"]),
    "atmosphere": dict(
        pro=["[A cozy|An inviting|A relaxed|A charming] [atmosphere|vibe|setting]", "[Attractive|Stylish|Pleasant] decor",
             "[A lovely|A pleasant|An inviting] patio", "[Good|Great|Easygoing] ambiance"],
        con=["[A drab|A dreary|A run-down|A tired] [interior|dining room|setting]", "[Uninviting|Cold|Lifeless] atmosphere",
             "[Dated|Worn|Tired] decor", "[Harsh|Unflattering] lighting and [little|no] ambiance"],
        npp=["a [cozy|inviting|relaxed|charming] [atmosphere|setting]", "[pleasant|stylish] decor"],
        npn=["a [drab|dreary|tired] [interior|setting]", "[dated|worn] decor", "a [lifeless|uninviting] atmosphere"]),
    "noise": dict(
        pro=["[A calm|A quiet|A peaceful], conversation-friendly [setting|room]", "[Comfortable|Pleasant] noise levels"],
        con=["[Excessive|Overwhelming|Constant] noise", "Music [too loud|blasting too loud] for conversation", "[A noisy|A loud|A deafening] dining room"],
        npp=["a [calm|quiet|peaceful] setting"],
        npn=["[excessive|overwhelming] noise", "a [deafening|noisy|loud] dining room"]),
    "seating": dict(
        pro=["[Ample|Plenty of|Generous] seating", "[Comfortable|Roomy] booths and [a spacious|an open] layout", "[Easy|No trouble] finding a table"],
        con=["[Limited|Cramped|Scarce] seating", "[Uncomfortable|Wobbly|Hard] [chairs|seats] and [crowded|cramped] tables",
             "[Too few|Not enough] tables", "Tables [crammed|packed|squeezed] too close together"],
        npp=["[ample|plenty of] seating", "a [spacious|roomy] layout"],
        npn=["[cramped|limited|scarce] seating", "[too few|not enough] tables", "[crowded|packed] tables"]),
    "parking": dict(
        pro=["[Easy|Convenient|Ample|Hassle-free] parking", "[A convenient|An easy-to-reach] location with [plenty of|ample] parking",
             "[A handy|A convenient|A roomy] lot right out front", "[No trouble|No hassle] finding a [spot|parking space]"],
        con=["[Difficult|Frustrating|Limited] parking", "[A cramped|A tiny|An undersized], often full [parking lot|lot]",
             "[Little|Hardly any|Scarce] parking nearby"],
        npp=["[easy|convenient|hassle-free] parking", "a [handy|convenient] lot out front"],
        npn=["[frustrating|difficult|limited] parking", "a [cramped|tiny] lot"]),
    "hours": dict(
        pro=["[Convenient|Generous|Late] opening hours", "[Open late|Early opening hours]"],
        con=["Posted hours that don't match [reality|actual hours]", "[Unreliable|Inaccurate|Inconsistent] opening hours",
             "[Closing|Shutting down|Locking up] early [without notice|ahead of posted hours|before the listed time]", "[Listed|Online] hours that aren't honored"],
        npp=["[convenient|generous] hours"],
        npn=["[unreliable|inaccurate] hours", "[inaccurate|misleading] posted hours", "early, unannounced closings"]),
    "drive_thru": dict(
        pro=["[A fast-moving|A quick|An efficient] drive-thru", "[Efficient|Speedy] drive-thru service"],
        con=["[A slow|A sluggish|A crawling] drive-thru", "[Long|Lengthy] drive-thru waits", "[A drive-thru that backs up|Drive-thru lines that back up] [constantly|at peak times|every morning]",
             "Garbled drive-thru orders"],
        npp=["a [fast|quick|efficient] drive-thru"],
        npn=["a [crawling|slow|sluggish] drive-thru", "[slow|long] drive-thru [service|waits]"]),
    "online": dict(
        pro=["[Reliable|Smooth|Dependable] mobile ordering", "[Fast|Prompt], accurate delivery", "Pickup orders ready [on time|when promised]"],
        con=["Mobile orders not [prepared|started] on time", "[Slow|Unreliable|Late] delivery", "Online orders that are [ignored|incomplete|delayed]",
             "App orders [that aren't ready|left unmade] at pickup"],
        npp=["[reliable|smooth] mobile ordering", "[prompt|fast] delivery"],
        npn=["[unreliable|ignored] mobile orders", "[slow|late] delivery", "[botched|delayed] online orders"]),
    "knowledge": dict(
        pro=["[Knowledgeable|Well-informed] staff with [good|helpful] recommendations", "[Well-trained|Capable|Competent] employees"],
        con=["[Poorly trained|Undertrained|Inexperienced] staff", "Employees [unfamiliar with|confused by] the menu",
             "[Staff|Employees|Workers] who [can't answer|struggle with|stumble over] [basic|simple] [menu questions|questions about the menu]"],
        npp=["[knowledgeable|well-informed] staff"],
        npn=["[poorly trained|undertrained] staff", "[staff|employees] [unfamiliar with|who don't know] the menu"]),
    "complaints": dict(
        pro=["Problems [resolved|fixed] [quickly|promptly] and politely", "Management that [makes things right|fixes mistakes]",
             "[Responsive|Accommodating] handling of mistakes"],
        con=["Complaints [brushed off|ignored|dismissed] by staff", "[Poor|Dismissive] handling of mistakes",
             "Management that [refuses|won't] [make things right|fix problems]", "[No|Little] effort to fix mistakes"],
        npp=["[responsive|accommodating] management"],
        npn=["[dismissive|poor] handling of complaints", "[unhelpful|indifferent] management"]),
    "consistency": dict(
        pro=["[Consistent|Reliable|Dependable] quality [from visit to visit|every time]", "[Steady|Reliable] standards"],
        con=["[Inconsistent|Uneven|Unpredictable] quality [between visits|from day to day]", "[A noticeable|A steady|A clear] decline in quality",
             "[An experience|Quality|Service] that [varies|changes|swings] [by shift|from shift to shift|depending on who's working]"],
        npp=["[consistent|dependable] quality"],
        npn=["[inconsistent|uneven|unpredictable] quality", "a [noticeable|steady] decline"]),
    "dietary": dict(
        pro=["[Good|Solid|Plenty of] options for special diets", "[Accommodating|Helpful|Flexible] with dietary needs",
             "A menu that [caters to|works for] [a range of|different] dietary needs", "[Careful|Thoughtful] [handling of|attention to] dietary requests",
             "[Real|Genuine|Plenty of] choices for diners with dietary restrictions", "[Easy|Painless] [ordering|dining] for [restricted diets|special diets]",
             "[Staff who take|Serious attention to] [allergies|dietary restrictions] [seriously|carefully]"],
        con=["[Few|Limited|Scarce] options for dietary restrictions", "[Little|Hardly any] choice for [vegetarians|vegans]",
             "[Unhelpful|Unclear] answers about allergens"],
        npp=["[solid|plenty of] options for special diets", "[careful|thoughtful] handling of dietary requests",
             "a menu that [caters to|works for] [different|varied] dietary needs"],
        npn=["[few|limited] dietary options", "[little|scarce] choice for vegetarians"]),
    "drinks": dict(
        pro=["[Excellent|Well-made|Delicious] {item}", "[Well-made|Excellent|Great] drinks", "[Standout|Memorable] {item}",
             "[A great|A strong|An appealing] drink menu"],
        con=["[Poorly made|Watery|Badly made] {item}", "[Watered-down|Overly sweet|Badly made] drinks", "[Disappointing|Inconsistent] {item}"],
        npp=["[excellent|well-made] drinks", "the [excellent|standout] {item}"],
        npn=["[poorly made|watered-down] drinks", "the [disappointing|watery] {item}"]),
    "desserts": dict(
        pro=["[Delicious|Excellent|Memorable] {item}", "[Memorable|Tempting|Excellent] desserts", "Desserts worth saving room for, [especially|like] the {item}",
             "[A standout|An outstanding|A memorable] {item}", "[Sweets|Desserts] that [are worth the visit alone|steal the show|people rave about]",
             "[Heavenly|Excellent|Superb] [desserts|sweets], [notably|including] the {item}", "A [strong|tempting|first-rate] dessert [menu|selection]"],
        con=["[Disappointing|Dry|Stale] {item}", "[Stale|Store-bought-tasting|Lackluster] desserts"],
        npp=["[memorable|delicious|first-rate] desserts", "the [delicious|excellent|heavenly] {item}", "a [tempting|strong] dessert selection"],
        npn=["[lackluster|stale] desserts", "the [stale|dry] {item}"]),
    "table_wait": dict(
        pro=["[Quick|Prompt] seating[| even at busy times]", "Reservations honored [on time|promptly]"],
        con=["[Long|Lengthy] waits for a table", "Reservations [not honored|ignored]", "[A disorganized|A chaotic] host stand"],
        npp=["[quick|prompt] seating"],
        npn=["[long|lengthy] waits for a table", "a [chaotic|disorganized] host stand"]),
    "equipment": dict(
        pro=["[Well-maintained|Reliable] equipment"],
        con=["Equipment that is [frequently|often|constantly] out of order", "[Broken|Malfunctioning] machines [limiting the menu|cutting items from the menu]"],
        npp=["[well-kept|reliable] equipment"],
        npn=["[constantly|frequently] broken equipment", "[malfunctioning|broken] machines"]),
}

# Generic product aspects (from negative_gen/banks.py) recur across many products, so they get varied phrasings.
PRODUCT_FLAWS = {
    "durability": dict(
        np=["[poor|weak|questionable] [long-term durability|longevity]", "[a short|a disappointing] lifespan", "[early|premature] failures"],
        bullet=["[Many|Some|Too many] units [fail|break|stop working] within [weeks|the first few weeks|a month]",
                "[Short|Disappointing|Questionable] lifespan", "[Prone to|Known for] [early|premature] failure"]),
    "qc": dict(
        np=["[inconsistent|spotty|uneven] quality control", "[defective|damaged] units"],
        bullet=["[Inconsistent|Spotty] quality control", "[Some|Several] units [arrive|show up] [damaged|defective]",
                "[Defective|Damaged] units [on arrival|out of the box]"]),
    "build": dict(
        np=["[flimsy|cheap-feeling|fragile] construction", "[cheap|thin|flimsy] materials"],
        bullet=["[Cheap|Flimsy|Thin], [fragile|cheap-feeling] materials", "Construction that [feels|seems] [flimsy|cheap|fragile]",
                "[Flimsy|Fragile] build quality"]),
    "price": dict(
        np=["[a price that's hard to justify|a steep price|an inflated price]", "[poor|weak] value for money", "[a high|a steep] price tag"],
        bullet=["Overpriced [for what you get|for the quality]", "[Steep|High|Hard-to-justify] price", "[Poor|Weak] value for money"]),
    "support": dict(
        np=["[unhelpful|slow|unresponsive] customer support", "[poor|frustrating] warranty service"],
        bullet=["Customer service is [slow|unhelpful|unresponsive]", "[Frustrating|Poor] warranty support", "[Unhelpful|Slow] responses from the seller"]),
    "instructions": dict(
        np=["[confusing|vague|poorly translated] instructions", "[unclear|unhelpful] directions"],
        bullet=["[Vague|Confusing|Poorly translated] instructions", "[Unclear|Unhelpful] setup directions"]),
    "description": dict(
        np=["[a misleading|an inaccurate] product description", "a listing that [oversells|overstates] it"],
        bullet=["Doesn't match the [photos|listing|description]", "[Misleading|Inaccurate] [listing|product description]",
                "[Looks|Performs] [different from|worse than] advertised"]),
}
PRODUCT_STRENGTHS = {
    "looks": dict(np=["an [attractive|appealing|sleek] design", "[good|stylish] looks"],
                  bullet=["[Attractive|Sleek|Stylish][, modern|] design", "[Looks|Appears] [more expensive than it is|great]"]),
    "price": dict(np=["a [low|budget-friendly|reasonable] price", "[good|solid] value"],
                  bullet=["[Affordable|Budget-friendly|Reasonable] price[| point]", "[Good|Solid] value for the money"]),
    "setup": dict(np=["[easy|quick|simple] setup"], bullet=["[Quick|Easy|Simple] to set up[| out of the box]", "[Hassle-free|Painless] setup"]),
    "size": dict(np=["a [compact|lightweight|portable] build"], bullet=["[Compact and lightweight|Lightweight and portable|Compact|Small and portable]", "[Easy|Convenient] to store"]),
    "packaging": dict(np=["[careful|secure|protective] packaging"],
                      bullet=["Arrives [well packaged|securely packed|well protected]", "[Careful|Secure|Protective] packaging"]),
}
