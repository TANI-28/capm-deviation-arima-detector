# GitHub Push Guide (Clean, No Errors)

Use this exact flow to avoid empty repos and "unrelated histories" errors.

Project folder:

`/Users/mugdhatomar/Documents/capm-deviation-arima-detector`

Target repo name:

`capm-deviation-arima-detector`

---

## Important Rules

1. **Do not create an empty GitHub repo in browser first**
2. **Do not create nested folders**
3. **Publish from GitHub Desktop in one step**

---

## Step-by-Step (GitHub Desktop)

### 1) Add local project

1. Open **GitHub Desktop**
2. **File → Add Local Repository…**
3. Choose folder:
   `/Users/mugdhatomar/Documents/capm-deviation-arima-detector`
4. If prompted, click **"create a repository"**
5. Click **Create Repository**

### 2) First commit

You should now see files in left panel (`src/`, `tests/`, `data/`, `README.md`).

1. Check all files
2. Summary:
   `Initial commit: CAPM deviation detector with ARIMA forecast residuals`
3. Click **Commit to main**

### 3) Publish to GitHub (one step)

1. Click **Publish repository** (top bar)
2. Name: `capm-deviation-arima-detector`
3. Description:
   `CAPM deviation signal engine with ARIMA residuals on Indian large-cap stocks`
4. Visibility: Public
5. Click **Publish Repository**

### 4) Verify

1. Click **View on GitHub**
2. Confirm these exist:
   - `src/`
   - `tests/`
   - `data/universe_sample.csv`
   - `README.md`

---

## If You Already Created an Empty GitHub Repo

Do **not** connect to that empty repo.

Either:

- Delete the empty repo on GitHub and follow steps above, or
- Publish with a **new name** from GitHub Desktop.

---

## Optional: Add Topics on GitHub

`quant`, `capm`, `arima`, `statsmodels`, `python`, `indian-equities`, `signal-engine`
