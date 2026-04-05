import pandas as pd
import os
import sys

# ============================================================
# HARDCODED BLACKLIST — used by KMP algorithm
# These are patterns that get scanned against every merchant name
# ============================================================
BLACKLIST_PATTERNS = [
    "unknown", "test", "temp", "crypto", "casino",
    "betting", "lottery", "anonymous", "offshore",
    "dark", "shadow", "fake", "scam", "fraud",
    "hack", "illegal", "unverified", "suspicious",
    "random", "dummy", "virtual", "hidden"
]

# ============================================================
# KNOWN LEGITIMATE MERCHANTS — used by LCS algorithm
# LCS compares every merchant against this list
# Low similarity = unfamiliar merchant = risk points added
# ============================================================
KNOWN_MERCHANTS = [
    "swiggy", "zomato", "zepto", "bigbasket", "dmart",
    "amazon", "flipkart", "netflix", "spotify", "bookmyshow",
    "irctc", "makemytrip", "phonpe", "paytm", "googlepay",
    "uber", "ola", "rapido", "blinkit", "jiomart",
    "myntra", "ajio", "nykaa", "meesho", "snapdeal"
]

# ============================================================
# RISK SCORING WEIGHTS — used by Greedy algorithm
# Each suspicious signal adds these points to the risk score
# ============================================================
RISK_WEIGHTS = {
    "blacklist_match":      25,   # KMP found a blacklisted pattern in merchant name
    "unusual_hour":         20,   # transaction between 11pm and 5am
    "high_amount":          20,   # amount is more than 10x user average
    "location_mismatch":    20,   # city differs from user's usual location
    "unfamiliar_merchant":  15,   # LCS similarity below 40% with all known merchants
    "typosquat_merchant":   20,   # LCS similarity between 40-70% — looks like real but slightly off
    "rapid_repeat":         20,   # 3+ transactions within 10 minutes
    "foreign_location":     25,   # location is outside India entirely
    "suspicious_category":  10,   # category is misc, crypto, or gambling
}

# Risk thresholds
# 0  - 30  = SAFE
# 31 - 60  = MEDIUM RISK
# 61+      = HIGH RISK

SUSPICIOUS_CATEGORIES = ["misc", "crypto", "gambling", "foreign", "unknown"]
INDIAN_CITIES = ["mumbai", "pune", "delhi", "bangalore", "hyderabad",
                 "chennai", "kolkata", "ahmedabad", "jaipur", "surat"]
FOREIGN_LOCATIONS = ["london", "dubai", "singapore", "new york", "hong kong",
                     "paris", "tokyo", "sydney", "toronto", "berlin"]
UNUSUAL_HOUR_START = 23   # 11pm
UNUSUAL_HOUR_END = 5      # 5am
RAPID_REPEAT_MINUTES = 10 # transactions within this window count as rapid
HIGH_AMOUNT_MULTIPLIER = 10 # amount > 10x average is flagged


# ============================================================
# FUNCTION: compute_failure_function
# ALGORITHM USED: KMP Preprocessing — builds the failure/prefix table
# WHAT IT DOES: Prepares a lookup table so KMP can skip characters on mismatch
# HOW IT WORKS:
#   1. Go through each character of the pattern
#   2. Find longest prefix that is also a suffix at each position
#   3. Store that length — this is how far back KMP jumps on mismatch
# ============================================================
def compute_failure_function(pattern):
    m = len(pattern)               # length of pattern
    failure = [0] * m              # failure[i] = longest prefix which is also suffix at i
    j = 0                          # length of current matching prefix
    i = 1                          # start from second character

    while i < m:
        # Characters match — extend current prefix suffix length
        if pattern[i] == pattern[j]:
            j += 1                 # prefix length grows
            failure[i] = j        # store at current position
            i += 1                # move forward
        else:
            if j != 0:
                # Fall back using failure table — skip already matched prefix
                j = failure[j - 1]
            else:
                # No fallback — store 0 and move forward
                failure[i] = 0
                i += 1
    return failure                 # return completed failure table


# ============================================================
# FUNCTION: kmp_search
# ALGORITHM USED: KMP — Knuth Morris Pratt Pattern Matching
# WHAT IT DOES: Checks if a pattern exists inside a text, returns True if found
# HOW IT WORKS:
#   1. Build failure table using compute_failure_function
#   2. Scan text and pattern together character by character
#   3. On mismatch use failure table to skip instead of restarting
#   4. Return True immediately when full pattern is matched
# ============================================================
def kmp_search(text, pattern):
    text = text.lower()            # lowercase for case insensitive matching
    pattern = pattern.lower()      # lowercase pattern too
    n = len(text)                  # length of text being searched
    m = len(pattern)               # length of pattern being searched for

    # Edge case — empty pattern means nothing to search
    if m == 0:
        return False

    # Build the failure table for this pattern
    failure = compute_failure_function(pattern)

    i = 0   # pointer for text
    j = 0   # pointer for pattern

    while i < n:
        # Characters match — advance both pointers
        if text[i] == pattern[j]:
            i += 1                 # move text pointer forward
            j += 1                 # move pattern pointer forward

        # Entire pattern matched — found it
        if j == m:
            return True

        # Mismatch — use failure table to skip
        elif i < n and text[i] != pattern[j]:
            if j != 0:
                j = failure[j - 1]   # jump back using failure table
            else:
                i += 1               # no jump possible, move text forward

    # Reached end of text without finding pattern
    return False


# ============================================================
# FUNCTION: scan_blacklist
# ALGORITHM USED: KMP applied repeatedly across all blacklist patterns
# WHAT IT DOES: Scans a merchant name against all blacklisted patterns
# HOW IT WORKS:
#   1. Loop through every pattern in BLACKLIST_PATTERNS
#   2. Run KMP search for each pattern against the merchant name
#   3. Return list of all patterns that matched
# ============================================================
def scan_blacklist(merchant_name):
    matched_patterns = []          # list to store all blacklist matches found

    for pattern in BLACKLIST_PATTERNS:
        # Run KMP for this blacklist pattern against merchant name
        if kmp_search(merchant_name, pattern):
            matched_patterns.append(pattern)   # record the match

    return matched_patterns        # return all matched blacklist patterns


# ============================================================
# FUNCTION: lcs_similarity
# ALGORITHM USED: LCS — Longest Common Subsequence using Dynamic Programming
# WHAT IT DOES: Scores how similar two merchant names are as a percentage
# HOW IT WORKS:
#   1. Build a 2D DP table of size (len(a)+1) x (len(b)+1)
#   2. Fill table — characters match: extend LCS, else take best neighbor
#   3. Bottom right cell = LCS length
#   4. Return as percentage of shorter string length
# ============================================================
def lcs_similarity(a, b):
    a = a.lower()                  # lowercase first string
    b = b.lower()                  # lowercase second string
    m = len(a)                     # rows in DP table
    n = len(b)                     # columns in DP table

    # Edge case — empty string means zero similarity
    if m == 0 or n == 0:
        return 0

    # Build DP table filled with zeros
    # dp[i][j] = LCS length of a[0..i-1] and b[0..j-1]
    dp = [[0] * (n + 1) for _ in range(m + 1)]

    # Fill table row by row
    for i in range(1, m + 1):
        for j in range(1, n + 1):

            # Characters match — extend LCS by 1 diagonally
            if a[i - 1] == b[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1

            else:
                # No match — carry forward best of top or left cell
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])

    # LCS length is bottom right cell
    lcs_length = dp[m][n]

    # Return similarity as percentage of shorter string
    return round((lcs_length / min(m, n)) * 100)


# ============================================================
# FUNCTION: check_merchant_similarity
# ALGORITHM USED: LCS applied across all known merchants
# WHAT IT DOES: Finds the most similar known merchant and returns similarity score
# HOW IT WORKS:
#   1. Run LCS between input merchant and every known merchant
#   2. Track the highest similarity score found
#   3. Return best score and the matched merchant name
#   4. Score < 40% = unfamiliar, 40-70% = typosquat suspect, 70%+ = likely legit
# ============================================================
def check_merchant_similarity(merchant_name):
    best_score = 0                 # highest similarity found so far
    best_match = ""                # name of most similar known merchant

    for known in KNOWN_MERCHANTS:
        # Compute LCS similarity between input and this known merchant
        score = lcs_similarity(merchant_name, known)

        # Update best match if this score is higher
        if score > best_score:
            best_score = score
            best_match = known     # record which merchant matched best

    return best_score, best_match  # return score and matched merchant name


# ============================================================
# FUNCTION: compute_risk_score
# ALGORITHM USED: Greedy — accumulate risk signals, highest weight signals first
# WHAT IT DOES: Calculates a total risk score for one transaction
# HOW IT WORKS:
#   1. Check each risk signal for this transaction
#   2. Add its weight to the total score if signal is triggered
#   3. Greedy — signals are checked in order of highest weight first
#   4. Return total score and list of reasons triggered
# ============================================================
def compute_risk_score(transaction, user_profile, blacklist_matches, similarity_score, similarity_match):
    score = 0                      # total risk score starts at zero
    reasons = []                   # list of reasons why risk points were added

    # --- SIGNAL 1: Foreign location (highest weight — 25 points) ---
    location = str(transaction['location']).lower()
    if location in FOREIGN_LOCATIONS:
        score += RISK_WEIGHTS['foreign_location']      # add 25 points
        reasons.append(f"Foreign location detected ({transaction['location']})")

    # --- SIGNAL 2: Blacklist match via KMP (25 points) ---
    if blacklist_matches:
        score += RISK_WEIGHTS['blacklist_match']       # add 25 points
        reasons.append(f"Blacklisted pattern found: {', '.join(blacklist_matches)}")

    # --- SIGNAL 3: Typosquat merchant via LCS (20 points) ---
    if 40 <= similarity_score <= 70:
        score += RISK_WEIGHTS['typosquat_merchant']    # add 20 points
        reasons.append(f"Merchant looks like '{similarity_match}' but may be fake (similarity: {similarity_score}%)")

    # --- SIGNAL 4: Location mismatch (20 points) ---
    if location in INDIAN_CITIES and location != user_profile['usual_location']:
        score += RISK_WEIGHTS['location_mismatch']     # add 20 points
        reasons.append(f"Unusual location: {transaction['location']} (usual: {user_profile['usual_location']})")

    # --- SIGNAL 5: Unusual hour (20 points) ---
    try:
        hour = int(str(transaction['time']).split(':')[0])   # extract hour from time string
        if hour >= UNUSUAL_HOUR_START or hour <= UNUSUAL_HOUR_END:
            score += RISK_WEIGHTS['unusual_hour']      # add 20 points
            reasons.append(f"Unusual hour: {transaction['time']}")
    except:
        pass

    # --- SIGNAL 6: High amount (20 points) ---
    try:
        amount = float(transaction['amount'])
        if amount > user_profile['avg_amount'] * HIGH_AMOUNT_MULTIPLIER:
            score += RISK_WEIGHTS['high_amount']       # add 20 points
            reasons.append(f"Unusually high amount: Rs {amount:,.0f} (your average: Rs {user_profile['avg_amount']:,.0f})")
    except:
        pass

    # --- SIGNAL 7: Unfamiliar merchant via LCS (15 points) ---
    if similarity_score < 40:
        score += RISK_WEIGHTS['unfamiliar_merchant']   # add 15 points
        reasons.append(f"Completely unfamiliar merchant (similarity to known merchants: {similarity_score}%)")

    # --- SIGNAL 8: Suspicious category (10 points) ---
    category = str(transaction['category']).lower()
    if category in SUSPICIOUS_CATEGORIES:
        score += RISK_WEIGHTS['suspicious_category']   # add 10 points
        reasons.append(f"Suspicious category: {transaction['category']}")

    return score, reasons          # return total score and all triggered reasons


# ============================================================
# FUNCTION: build_user_profile
# ALGORITHM USED: None — statistical derivation from transaction history
# WHAT IT DOES: Derives normal behaviour from the transaction CSV
# HOW IT WORKS:
#   1. Find the most frequent city = usual location
#   2. Calculate mean transaction amount = average spend
#   3. Collect all merchants appearing 2+ times = known merchants
# ============================================================
def build_user_profile(df):
    profile = {}

    # Find most frequent location — this is the user's home city
    profile['usual_location'] = df['location'].str.lower().mode()[0]

    # Calculate average transaction amount
    profile['avg_amount'] = df['amount'].astype(float).mean()

    # Find merchants that appear more than once — user's regular merchants
    merchant_counts = df['merchant'].str.lower().value_counts()
    profile['regular_merchants'] = list(merchant_counts[merchant_counts >= 2].index)

    return profile


# ============================================================
# FUNCTION: detect_rapid_repeat
# ALGORITHM USED: Greedy sliding window scan
# WHAT IT DOES: Flags transactions that happen too rapidly in sequence
# HOW IT WORKS:
#   1. Sort transactions by time
#   2. For each transaction check if 3+ transactions happened within 10 minutes
#   3. Flag all transactions in that window as rapid repeat
# ============================================================
def detect_rapid_repeat(df):
    flagged_ids = set()            # set of transaction IDs flagged for rapid repeat

    # Convert time column to minutes since midnight for easy comparison
    def to_minutes(t):
        try:
            h, m = str(t).split(':')
            return int(h) * 60 + int(m)   # convert HH:MM to total minutes
        except:
            return 0

    df = df.copy()
    df['time_minutes'] = df['time'].apply(to_minutes)   # add numeric time column

    # Scan each transaction
    for i in range(len(df)):
        current_time = df.iloc[i]['time_minutes']        # time of this transaction
        window = []                                       # transactions within 10 min window

        # Check all other transactions for proximity
        for j in range(len(df)):
            if abs(df.iloc[j]['time_minutes'] - current_time) <= RAPID_REPEAT_MINUTES:
                window.append(df.iloc[j]['id'])          # add to window

        # If 3 or more transactions in window — flag all of them
        if len(window) >= 3:
            for tid in window:
                flagged_ids.add(tid)                     # mark as rapid repeat

    return flagged_ids             # return all flagged transaction IDs


# ============================================================
# FUNCTION: print_report
# ALGORITHM USED: None — just formatted printing
# WHAT IT DOES: Prints the full fraud detection report to terminal
# HOW IT WORKS:
#   1. Print summary stats first
#   2. Print HIGH RISK transactions first, then MEDIUM, then SAFE
#   3. Show reasons for every flagged transaction
# ============================================================
def print_report(results, user_profile):
    print("\n============================================")
    print("        UPI FRAUD DETECTION REPORT         ")
    print("============================================")

    # Print user profile derived from CSV
    print(f"Usual location : {user_profile['usual_location'].title()}")
    print(f"Average amount : Rs {user_profile['avg_amount']:,.0f}")
    print(f"Transactions   : {len(results)}")

    # Count each risk level
    high   = sum(1 for r in results if r['risk_level'] == "HIGH RISK")
    medium = sum(1 for r in results if r['risk_level'] == "MEDIUM RISK")
    safe   = sum(1 for r in results if r['risk_level'] == "SAFE")

    print(f"\nHIGH RISK    : {high}")
    print(f"MEDIUM RISK  : {medium}")
    print(f"SAFE         : {safe}")
    print("--------------------------------------------")

    # Print each result sorted by score — highest risk first
    for r in results:

        # Risk label with symbol
        if r['risk_level'] == "HIGH RISK":
            label = "HIGH RISK"
            symbol = "[!!!]"
        elif r['risk_level'] == "MEDIUM RISK":
            label = "MEDIUM RISK"
            symbol = "[!]  "
        else:
            label = "SAFE"
            symbol = "[OK] "

        # Print transaction summary line
        print(f"\n{symbol} {label} -- {r['id']} | Score: {r['score']}")
        print(f"   Merchant  : {r['merchant']}")
        print(f"   Amount    : Rs {float(r['amount']):,.0f}")
        print(f"   Time      : {r['time']}")
        print(f"   Location  : {r['location']}")

        # Print reasons only if transaction was flagged
        if r['reasons']:
            print("   Reasons   :")
            for reason in r['reasons']:
                print(f"     * {reason}")

    print("\n============================================")
    print("Report complete. Stay safe!")
    print("============================================\n")


# ============================================================
# MAIN — entry point of the program
# WHAT IT DOES: Reads CSV, runs all algorithms, prints report
# HOW IT WORKS:
#   1. Read CSV file path from command line argument
#   2. Load CSV using pandas
#   3. Build user profile from transaction history
#   4. Detect rapid repeat transactions
#   5. Run KMP + LCS + Greedy on every transaction
#   6. Sort results by risk score descending
#   7. Print full report
# ============================================================
if __name__ == "__main__":

    # Check if CSV file path was provided as argument
    if len(sys.argv) < 2:
        print("Usage: python fraud_detector.py transactions.csv")
        sys.exit(1)

    csv_path = sys.argv[1]         # get CSV path from command line

    # Check if file actually exists
    if not os.path.exists(csv_path):
        print(f"Error: File '{csv_path}' not found.")
        sys.exit(1)

    # Load CSV into dataframe
    print(f"\nLoading transactions from {csv_path}...")
    df = pd.read_csv(csv_path)

    # Strip whitespace from column names and string values
    df.columns = df.columns.str.strip()
    df = df.map(lambda x: x.strip() if isinstance(x, str) else x)

    print(f"Loaded {len(df)} transactions.")
    print("Analysing...")

    # Step 1: Build user profile from transaction history
    user_profile = build_user_profile(df)

    # Step 2: Detect rapid repeat transaction IDs
    rapid_repeat_ids = detect_rapid_repeat(df)

    # Step 3: Run fraud detection on every transaction
    results = []

    for _, row in df.iterrows():
        merchant = str(row['merchant'])   # get merchant name

        # Run KMP — scan merchant against blacklist
        blacklist_matches = scan_blacklist(merchant)

        # Run LCS — check merchant similarity to known merchants
        similarity_score, similarity_match = check_merchant_similarity(merchant)

        # Run Greedy — compute total risk score from all signals
        score, reasons = compute_risk_score(
            row, user_profile, blacklist_matches, similarity_score, similarity_match
        )

        # Add rapid repeat penalty if this transaction was flagged
        if row['id'] in rapid_repeat_ids:
            score += RISK_WEIGHTS['rapid_repeat']
            reasons.append("Rapid repeated transactions detected")

        # Classify risk level based on final score
        if score >= 61:
            risk_level = "HIGH RISK"
        elif score >= 31:
            risk_level = "MEDIUM RISK"
        else:
            risk_level = "SAFE"

        # Store result for this transaction
        results.append({
            'id':         row['id'],
            'merchant':   merchant,
            'amount':     row['amount'],
            'time':       row['time'],
            'location':   row['location'],
            'score':      score,
            'risk_level': risk_level,
            'reasons':    reasons
        })

    # Step 4: Sort results by score descending — highest risk first
    results.sort(key=lambda x: x['score'], reverse=True)

    # Step 5: Print the full report
    print_report(results, user_profile)
