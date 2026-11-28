import os
import time
from datetime import datetime, timezone
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title='Transaction Monitor', layout='wide')

# ---- load the trained model (made in the Colab notebook) ----
# Cached so the model is loaded once per server and shared by every visitor,
# instead of being reloaded on every rerun.
@st.cache_resource
def load_bundle():
    return joblib.load('model.joblib')


@st.cache_data
def load_stream():
    return pd.read_csv('new_transactions.csv')


REQUIRED_COLUMNS = ['transaction_id', 'amount', 'customer_typical_amount',
                    'transactions_last_hour', 'minutes_since_previous', 'account_age_days']


@st.cache_data
def load_reference():
    """Typical ranges from past transactions, used only to explain flags.
    Returns None if history.csv can't be read, so the app can still score
    transactions and say plainly that explanations are unavailable."""
    try:
        h = pd.read_csv('history.csv')
        ratio = h['amount'] / h['customer_typical_amount']
        ref = {
            'ratio_high': ratio.quantile(0.95),
            'amount_high': h['amount'].quantile(0.95),
            'last_hour_high': h['transactions_last_hour'].quantile(0.95),
            'gap_low': h['minutes_since_previous'].quantile(0.05),
            'age_low': h['account_age_days'].quantile(0.05),
        }
    except Exception:
        return None
    if any(pd.isna(v) for v in ref.values()):
        return None
    return ref


def to_number(v):
    """Return v as a float, or None if it is missing, text, or infinite."""
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) else None


def data_problem(amount, typical, last_hour, gap, age):
    """Describe what is wrong with a transaction's data, or return None if it is usable.
    An invalid amount can't be scored or ranked by dollar impact, so it must not
    be shown as OK or sorted as if it were a real number."""
    if amount is None or amount <= 0:
        return 'amount is missing or not a positive number'
    if typical is None or typical <= 0:
        return "customer's typical amount is missing or not a positive number"
    if last_hour is None or last_hour < 0:
        return 'transactions in the last hour is missing or negative'
    if gap is None or gap < 0:
        return 'minutes since previous transaction is missing or negative'
    if age is None or age < 0:
        return 'account age is missing or negative'
    return None


bundle = load_bundle()
model = bundle['model']
history_scores = bundle['history_scores']
features = bundle['features']


def score(amount, typical, last_hour, gap, age):
    """Turn one transaction into the five features and return its anomaly score."""
    row = pd.DataFrame([{
        'log_amount': np.log1p(amount),
        'amount_ratio': amount / typical,
        'transactions_last_hour': last_hour,
        'log_gap': np.log1p(gap),
        'log_age': np.log1p(age),
    }])[features]
    return -model.score_samples(row)[0]


NO_SINGLE_REASON = ('No single value stands out; the combination is unusual. '
                    'Compare all five values with the customer\'s history before deciding, '
                    'and do not clear it just because no reason is listed.')
NO_EXPLANATION = ('Explanation unavailable: past-transaction data (history.csv) could not be '
                  'loaded. The flag itself is still valid. Review the values by hand and ask '
                  'the app owner to restore history.csv.')


def reasons(amount, typical, last_hour, gap, age):
    """Plain-language reasons a transaction looks unusual, compared with history.
    This only explains the flag; it does not change the score or the cutoff.
    Returns None if no explanation can be computed, or [] if no single value stands out."""
    ref = load_reference()
    if ref is None:
        return None
    out = []
    if amount / typical >= ref['ratio_high']:
        out.append(f"{amount / typical:.1f}x the customer's typical amount")
    if amount >= ref['amount_high']:
        out.append(f"large amount (${amount:,.0f})")
    if last_hour >= ref['last_hour_high']:
        out.append(f"{last_hour:.0f} transactions in the last hour")
    if gap <= ref['gap_low']:
        out.append(f"only {gap:.1f} min since previous transaction")
    if age <= ref['age_low']:
        out.append(f"new account ({age:.0f} days old)")
    return out


def reason_text(found):
    if found is None:
        return 'explanation unavailable (history.csv not loaded)'
    if not found:
        return 'no single value stands out (check all five values)'
    return '; '.join(found)


# ---- sidebar: the review budget ----
st.title('Transaction Monitor')
st.write('Each new transaction is scored by Isolation Forest. '
         'If the score is above the cutoff, it goes to review.')

# The approved review share. Any change needs a written reason and is logged,
# so every review can be traced back to the threshold in force and why it was chosen.
APPROVED_PCT = 4
LOG_FILE = 'threshold_log.csv'
LOG_COLUMNS = ['time_utc', 'old_pct', 'new_pct', 'changed_by', 'reason']


def read_log():
    if not os.path.exists(LOG_FILE):
        return pd.DataFrame(columns=LOG_COLUMNS)
    try:
        return pd.read_csv(LOG_FILE)
    except Exception:
        return None


def write_log(entry):
    """Append one change to the log. Returns False if it could not be saved."""
    try:
        pd.DataFrame([entry], columns=LOG_COLUMNS).to_csv(
            LOG_FILE, mode='a', index=False, header=not os.path.exists(LOG_FILE))
        return True
    except Exception:
        return False


@st.cache_data
def threshold_evidence():
    """How each review share would have performed on the labeled transactions.
    Uses the same score() and cutoff formula as the app. Returns None if there
    are no usable labels, so the app can say the threshold is unvalidated."""
    try:
        d = pd.read_csv('new_transactions.csv')
    except Exception:
        return None
    if 'needs_review' not in d.columns or any(c not in d.columns for c in REQUIRED_COLUMNS):
        return None
    rows = []
    for _, r in d.iterrows():
        vals = [to_number(r[c]) for c in REQUIRED_COLUMNS[1:]]
        label = to_number(r['needs_review'])
        if data_problem(*vals) or label not in (0, 1):
            continue
        rows.append((score(*vals), vals[0], label))
    if not rows:
        return None
    scores, amounts, labels = (np.array(x) for x in zip(*rows))
    total_bad = labels.sum()
    if total_bad == 0:
        return None
    out = []
    for p in range(1, 11):
        c = np.percentile(history_scores, 100 - p)
        flag = scores > c
        caught = int((flag & (labels == 1)).sum())
        out.append({'review %': p,
                    'sent to review': int(flag.sum()),
                    'needed review, caught': caught,
                    'share of flags that needed review': f'{caught / max(flag.sum(), 1):.0%}',
                    'share of problem transactions caught': f'{caught / total_bad:.0%}',
                    'missed $': round(float(amounts[~flag & (labels == 1)].sum()), 2)})
    return pd.DataFrame(out), len(rows), int(total_bad)


if 'applied_pct' not in st.session_state:
    st.session_state.applied_pct = APPROVED_PCT

st.sidebar.subheader('Review threshold')
proposed = st.sidebar.slider('Send this share of transactions to review (%)', 1, 10,
                             st.session_state.applied_pct)
if proposed != st.session_state.applied_pct:
    st.sidebar.warning(f'Not applied yet. Reviews still use '
                       f'**{st.session_state.applied_pct}%**. To change the threshold, '
                       'enter your name and the reason, then press Apply. '
                       'The change is logged.')
    who = st.sidebar.text_input('Your name')
    why = st.sidebar.text_area('Reason for the change (e.g. evidence or approval)')
    if st.sidebar.button('Apply change'):
        if len(who.strip()) < 2 or len(why.strip()) < 10:
            st.sidebar.error('Not applied: a name and a reason of at least 10 characters '
                             'are required, so the change can be explained later.')
        else:
            entry = {'time_utc': datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S'),
                     'old_pct': st.session_state.applied_pct, 'new_pct': proposed,
                     'changed_by': who.strip(), 'reason': why.strip()}
            if write_log(entry):
                st.session_state.applied_pct = proposed
                st.rerun()
            else:
                st.sidebar.error('Not applied: the change could not be written to the log, '
                                 'and an unlogged change cannot be defended later. '
                                 'Ask the app owner to check that the app can write '
                                 f'{LOG_FILE}, then try again.')

pct = st.session_state.applied_pct
cutoff = np.percentile(history_scores, 100 - pct)
st.sidebar.write(f'In use: **{pct}%** (score cutoff **{cutoff:.3f}**)')
if pct != APPROVED_PCT:
    st.sidebar.caption(f'This differs from the approved default of {APPROVED_PCT}%. '
                       'See the change log below for the reason.')
st.sidebar.caption('The cutoff is set from past transactions: '
                   'a transaction scoring above it is more unusual than the top '
                   f'{pct}% of history.')

with st.sidebar.expander('Why this threshold? (evidence)'):
    ev = threshold_evidence()
    if ev is None:
        st.warning('No labeled transactions are available, so this threshold has not been '
                   'checked against known outcomes. Treat it as unvalidated, and do not '
                   'change it until labeled data (a needs_review column) is available.')
    else:
        table_ev, n_rows, n_bad = ev
        row = table_ev[table_ev['review %'] == pct].iloc[0]
        st.write(f"On {n_rows} labeled transactions ({n_bad} needed review), {pct}% sends "
                 f"{row['sent to review']} to review and catches "
                 f"{row['share of problem transactions caught']} of the problem "
                 f"transactions; {row['share of flags that needed review']} of flags "
                 f"needed review. ${row['missed $']:,.2f} of problem transactions "
                 "would be missed.")
        st.dataframe(table_ev, hide_index=True)

with st.sidebar.expander('Threshold change log'):
    st.caption('Limitation: this log is saved to a file, which Streamlit Cloud resets '
               'when the app restarts, so it is not a permanent record. The name field is '
               'also not a verified login. In production, the log would be stored in a '
               'database and each change tied to a signed-in user.')
    log = read_log()
    if log is None:
        st.warning(f'The change log ({LOG_FILE}) could not be read, so past changes '
                   'cannot be shown. Ask the app owner to check the file.')
    elif log.empty:
        st.write(f'No changes. The approved default of {APPROVED_PCT}% is in use.')
    else:
        st.dataframe(log, hide_index=True)

tab1, tab2 = st.tabs(['Check one transaction', 'Live stream'])

# ---- tab 1: type in one transaction ----
with tab1:
    c1, c2 = st.columns(2)
    amount = c1.number_input('Amount ($)', min_value=1.0, value=60.0)
    typical = c1.number_input("Customer's typical amount ($)", min_value=1.0, value=50.0)
    last_hour = c1.number_input('Transactions in the last hour', min_value=0, value=1)
    gap = c2.number_input('Minutes since previous transaction', min_value=0.0, value=120.0)
    age = c2.number_input('Account age (days)', min_value=0, value=700)

    if st.button('Score this transaction'):
        s = score(amount, typical, last_hour, gap, age)
        if s > cutoff:
            st.error(f'REVIEW  (score {s:.3f}, cutoff {cutoff:.3f})')
        else:
            st.success(f'OK  (score {s:.3f}, cutoff {cutoff:.3f})')
        share = (history_scores < s).mean() * 100
        st.write(f'This is more unusual than {share:.0f}% of past transactions.')
        if s > cutoff:
            found = reasons(amount, typical, last_hour, gap, age)
            if found is None:
                st.warning(NO_EXPLANATION)
            elif not found:
                st.warning(NO_SINGLE_REASON)
            else:
                st.write('**Why:** ' + reason_text(found))

# ---- tab 2: transactions arriving one by one ----
with tab2:
    st.write('Press the button. The app receives the new transactions one at a time '
             'and scores each one as it arrives.')
    speed = st.select_slider('Speed', options=['Slow', 'Medium', 'Fast'], value='Medium')
    pause = {'Slow': 0.5, 'Medium': 0.15, 'Fast': 0.02}[speed]

    if st.button('Start the stream'):
        try:
            stream = load_stream()
        except Exception:
            st.error('The transaction file (new_transactions.csv) could not be read, so no '
                     'transactions were checked. Make sure the file is in the app folder and '
                     'is a valid CSV, then press the button again.')
            st.stop()
        missing = [c for c in REQUIRED_COLUMNS if c not in stream.columns]
        if missing:
            st.error('The transaction file is missing these columns: ' + ', '.join(missing) +
                     '. No transactions were checked, because they cannot be scored or ranked '
                     'without them. Fix the file and press the button again.')
            st.stop()
        if load_reference() is None:
            st.warning(NO_EXPLANATION)
        box = st.empty()
        counts = st.empty()
        st.subheader('Sent to review (largest amounts first)')
        table = st.empty()
        flagged = []
        skipped = []

        for i, r in stream.iterrows():
            tid = r['transaction_id'] if pd.notna(r['transaction_id']) else f'row {i + 1}'
            amount = to_number(r['amount'])
            typical = to_number(r['customer_typical_amount'])
            last_hour = to_number(r['transactions_last_hour'])
            gap = to_number(r['minutes_since_previous'])
            age = to_number(r['account_age_days'])
            problem = data_problem(amount, typical, last_hour, gap, age)
            if problem:
                # not scored, not ranked, and never shown as "ok"
                skipped.append({'id': tid, 'problem': problem})
                box.warning(f'{tid}: NOT CHECKED, {problem}')
                counts.write(f'Received **{i + 1}** of {len(stream)}.  '
                             f'Sent to review: **{len(flagged)}**.  '
                             f'Not checked: **{len(skipped)}**')
                time.sleep(pause)
                continue
            s = score(amount, typical, last_hour, gap, age)
            msg = f"{tid}: ${amount:.2f}  score {s:.3f}"
            if s > cutoff:
                flagged.append({'id': tid, 'amount': amount,
                                'typical': typical,
                                'last_hour': last_hour,
                                'score': round(s, 3),
                                'why flagged': reason_text(
                                    reasons(amount, typical, last_hour, gap, age))})
                # only resend the table when it actually changes;
                # biggest dollar amounts on top so reviewers see the costliest first
                table.dataframe(pd.DataFrame(flagged).sort_values('amount', ascending=False),
                                hide_index=True)
                box.error(msg + '  ->  REVIEW')
            else:
                box.info(msg + '  ->  ok')
            counts.write(f'Received **{i + 1}** of {len(stream)}.  '
                         f'Sent to review: **{len(flagged)}**.  '
                         f'Not checked: **{len(skipped)}**')
            time.sleep(pause)

        if skipped:
            st.warning(f'Done, but {len(skipped)} transactions were NOT checked because their '
                       'data is missing or invalid. They have no fraud score and are not in the '
                       'review list, so they have not been cleared. Review them by hand or fix '
                       'them in the source file and run the stream again.')
            st.subheader('Not checked: data needs fixing')
            st.dataframe(pd.DataFrame(skipped), hide_index=True)
        else:
            st.success(f'Done. {len(flagged)} transactions were sent to review.')
        if flagged:
            st.write(f"Dollars sent to review: **${sum(f['amount'] for f in flagged):,.2f}**")
            n_unexplained = sum(f['why flagged'].startswith(('no single', 'explanation unavailable'))
                                for f in flagged)
            if n_unexplained:
                st.info(f'{n_unexplained} flagged transactions have no single stand-out reason '
                        'or no explanation. Check all five values for those before deciding.')

        # if the file has an answer key, check how we did
        if 'needs_review' in stream.columns:
            answer = stream.set_index('transaction_id')['needs_review']
            hits = sum(answer[f['id']] for f in flagged)
            st.write(f'{hits} of the {len(flagged)} flagged transactions really needed '
                     f'review. In total, {answer.sum()} transactions needed review.')
