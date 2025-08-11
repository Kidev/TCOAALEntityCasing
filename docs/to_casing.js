// Seeded RNG (Mulberry32)
function mulberry32(seed) {
    let t = seed >>> 0;
    return function() {
        t |= 0; t = (t + 0x6D2B79F5) | 0;
        let r = Math.imul(t ^ (t >>> 15), 1 | t);
        r ^= r + Math.imul(r ^ (r >>> 7), 61 | r);
        return ((r ^ (r >>> 14)) >>> 0) / 4294967296;
    };
}

// Helpers
function normalizeObjectProbs(obj) {
    const total = Object.values(obj).reduce((a,b)=>a+b,0);
    if (!total) return {};
    const out = {};
    for (const [k,v] of Object.entries(obj)) out[k] = v/total;
    return out;
}
function productCombine(d1, d2, w1=1.0, w2=1.0) {
    const keys = new Set([...Object.keys(d1), ...Object.keys(d2)]);
    const out = {};
    for (const k of keys) {
        const p1 = d1[k] ?? 0, p2 = d2[k] ?? 0;
        out[k] = (p1>0?Math.pow(p1,w1):0) * (p2>0?Math.pow(p2,w2):0);
    }
    return normalizeObjectProbs(out);
}
function argmax(obj) {
    let bestK=null, bestV=-1;
    for (const k of Object.keys(obj).sort()) { // stable tie-break
        const v = obj[k];
        if (v > bestV) { bestV = v; bestK = k; }
    }
    return bestK ?? Object.keys(obj)[0];
}
function sampleFrom(obj, rnd) {
    const total = Object.values(obj).reduce((a,b)=>a+b,0);
    if (total <= 0) return Object.keys(obj)[0];
    let x = rnd()*total;
    for (const [k,p] of Object.entries(obj)) { x -= p; if (x <= 0) return k; }
    return Object.keys(obj).at(-1);
}

// Tokenization: support straight (') and curly (’) apostrophes; keep digits (e.g., s0uL
function wordTokensWithOthers(sentence) {
    const out=[];
    const re=/[A-Za-z0-9]+(?:['\u2019][A-Za-z0-9]+)*/g; // allow multiple apostrophe groups
    let idx=0, m;
    while ((m=re.exec(sentence))) {
        if (m.index > idx) out.push({kind:'other', text: sentence.slice(idx, m.index)});
        out.push({kind:'word', text: m[0]});
        idx = re.lastIndex;
    }
    if (idx < sentence.length) out.push({kind:'other', text: sentence.slice(idx)});
    return out;
}

// Normalize base for lexicon lookup: lowercase + normalize curly ’ to straight '
function normalizeBase(w) {
    if (!w) return "";
    // Unicode normalize then strip diacritics (é -> e), normalize again
    let s = w.normalize('NFKC');
    s = s.normalize('NFKD').replace(/\p{M}+/gu, '').normalize('NFKC');

    // Unify apostrophes to ASCII '
    s = s.replace(/[\u2018\u2019\u02BC\uFF07]/g, "'");

    // Lowercase
    s = s.toLowerCase();

    // Collapse multiple apostrophes and trim leading/trailing ones
    s = s.replace(/'+/g, "'").replace(/^'+|'+$/g, "");

    // Map stylistic zero to 'o' for lexicon lookup (Entity sometimes uses 0 for o)
    s = s.replace(/0/g, "o");

    // Keep only a–z, 0–9 and apostrophe (tokenizer should already ensure this)
    s = s.replace(/[^a-z0-9']/g, "");

    return s;
}

function distFromBasicEntry(entry) {
    const d={}; for (const it of entry) d[it.val] = it.p; return d;
}

// Unknown-word styling (probabilistic rules)
const LETTER_P = {
    a:0.1918,b:0.3763,c:0.3366,d:0.3033,e:0.1809,f:0.3699,g:0.5081,h:0.4562,i:0.1679,
    j:0.5000,k:0.5312,l:0.9216,m:0.3500,n:0.2404,o:0.2732,p:0.4118,q:0.3333,r:0.4892,
    s:0.4281,t:0.3975,u:0.2630,v:0.4302,w:0.4062,x:0.4444,y:0.3333,z:0.3333
};
const VOWELS = new Set(['a','e','i','o','u']);

function styleUnknownWord(base, mode, rnd, prevBase) {
    const letters = base.split('');
    if (letters.length === 0) return base;

    // Single-letter special cases
    if (letters.length === 1) {
        const ch = letters[0];
        if (ch === 'i') return (mode==='argmax') ? 'I' : ((rnd()<0.95)?'I':'i');
        const p = LETTER_P[ch];
        if (p == null) return base;
        return (mode==='argmax')
        ? ((p>0.5)?ch.toUpperCase():ch)
        : ((rnd()<p)?ch.toUpperCase():ch);
    }

    const up = new Array(letters.length).fill(false);

    // Sentence start boost: uppercase first letter
    if (prevBase === 'BOS') up[0] = true;

    if (mode === 'argmax') {
        // Uppercase if letter's probability > 0.5
        for (let i=0;i<letters.length;i++) {
            if (up[i]) continue;
            const ch=letters[i]; const p=LETTER_P[ch];
            if (p != null && p > 0.5) up[i] = true;
        }
    } else {
        // Sample per letter by its probability
        for (let i=0;i<letters.length;i++) {
            if (i===0 && up[0]) continue;
            const ch=letters[i]; const p=LETTER_P[ch];
            if (p != null && rnd()<p) up[i] = true;
        }
    }

    // Always uppercase 'l'
    for (let i=0;i<letters.length;i++) if (letters[i]==='l') up[i]=true;

    // Double-consonant: uppercase both
    for (let i=1;i<letters.length;i++) {
        if (letters[i]===letters[i-1] && !VOWELS.has(letters[i])) { up[i-1]=true; up[i]=true; }
    }

    // Avoid two adjacent lowercase consonants
    for (let i=1;i<letters.length;i++) {
        if (!up[i-1] && !up[i] && !VOWELS.has(letters[i-1]) && !VOWELS.has(letters[i])) {
            if (mode==='argmax') {
                up[i] = true;
            } else {
                (rnd()<0.5) ? (up[i-1]=true) : (up[i]=true);
            }
        }
    }

    // Ensure at least one uppercase
    if (!up.some(Boolean)) {
        // pick letter with highest P
        let bi=0, bp=-1;
        for (let i=0;i<letters.length;i++) { const p=LETTER_P[letters[i]] ?? 0; if (p>bp){bp=p;bi=i;} }
        up[bi]=true;
    }

    // Build variant
    let out='';
    for (let i=0;i<letters.length;i++) {
        const ch=letters[i];
        if (ch>='a' && ch<='z') out += (up[i]?ch.toUpperCase():ch);
        else out += ch;
    }
    return out;
}

// Core selection using ADV_LEXICON (with robust apostrophe handling)
function chooseVariant(baseRaw, prevBaseRaw, nextBaseRaw, {
    advLexicon,
    backoffLexicon=null,
    mode='sample',
    rnd=Math.random,
    prevWeight=1.0,
    nextWeight=1.0
}) {
    // Normalize bases for consistent lexicon keys
    const base = normalizeBase(baseRaw);
    const prevBase = normalizeBase(prevBaseRaw);
    const nextBase = normalizeBase(nextBaseRaw);

    const entry = advLexicon?.[base];
    if (entry) {
        const keyPN = prevBase + '|' + nextBase;
        if (entry.prevNext && entry.prevNext[keyPN]) {
            const dist = {...entry.prevNext[keyPN]};
            return (mode === 'argmax') ? argmax(dist) : sampleFrom(dist, rnd);
        } else {
            const havePrev = entry.prev && entry.prev[prevBase];
            const haveNext = entry.next && entry.next[nextBase];
            let dist;
            if (havePrev && haveNext) {
                dist = productCombine(entry.prev[prevBase], entry.next[nextBase], prevWeight, nextWeight);
            } else if (havePrev) {
                dist = {...entry.prev[prevBase]};
            } else if (haveNext) {
                dist = {...entry.next[nextBase]};
            } else {
                dist = {...entry.variants};
            }
            return (mode === 'argmax') ? argmax(dist) : sampleFrom(dist, rnd);
        }
    }

    if (backoffLexicon && backoffLexicon[base]) {
        const d = distFromBasicEntry(backoffLexicon[base]);
        return (mode === 'argmax') ? argmax(d) : sampleFrom(d, rnd);
    }

    // Unknown word: probabilistic style
    return styleUnknownWord(base, mode, rnd, prevBase);
}

// Public API
function entityCaseAdvanced(text, mode='argmax', seed=12345, prevWeight=1.0, nextWeight=1.0) {
    const rnd = mulberry32(seed);
    const adv = (typeof ADV_LEXICON !== 'undefined') ? ADV_LEXICON : null;
    const basic = (typeof LEXICON !== 'undefined') ? LEXICON : null;

    const tokens = wordTokensWithOthers(text);
    const wordIdx = [], bases=[];
    for (let i=0;i<tokens.length;i++) {
        if (tokens[i].kind==='word') {
            wordIdx.push(i);
            bases.push(normalizeBase(tokens[i].text)); // <-- normalize for lookup
        }
    }
    for (let k=0;k<wordIdx.length;k++) {
        const idx = wordIdx[k];
        const baseRaw = tokens[idx].text;         // original token text
        const base = bases[k];                    // normalized base
        const prevBase = (k===0)?'BOS':bases[k-1];
        const nextBase = (k===wordIdx.length-1)?'EOS':bases[k+1];

        const variant = chooseVariant(base, prevBase, nextBase, {
            advLexicon: adv,
            backoffLexicon: basic,
            mode,
            rnd,
            prevWeight,
            nextWeight
        });

        tokens[idx].text = variant;
    }
    return tokens.map(t=>t.text).join('');
}

// Live update wiring
const inputField = document.getElementById('inputText');
const outputDiv = document.getElementById('output');
const modeSelect = document.getElementById('mode');
const seedInput = document.getElementById('seed');
//const prevInput = document.getElementById('prevWeight');
//const nextInput = document.getElementById('nextWeight');

let debounceId = null;
function scheduleRun() {
    if (debounceId) cancelAnimationFrame(debounceId);
    debounceId = requestAnimationFrame(runTransform);
}
function runTransform() {
    const text = inputField.value || "";
    const mode = modeSelect.value;
    const seed = parseInt(seedInput.value) || 0;
    const prevW = 1.0;//parseFloat(prevInput.value) || 0;
    const nextW = 1.0;//parseFloat(nextInput.value) || 0;
    try {
        const result = entityCaseAdvanced(text, mode, seed, prevW, nextW);
        outputDiv.textContent = result;
    } catch (err) {
        console.error(err);
        outputDiv.textContent = "(Error during transformation)";
    }
}
modeSelect.addEventListener('change', () => {
    seedInput.disabled = (modeSelect.value !== 'sample');
    scheduleRun();
});
inputField.addEventListener('input', scheduleRun);
seedInput.addEventListener('input', scheduleRun);
//prevInput.addEventListener('input', scheduleRun);
//nextInput.addEventListener('input', scheduleRun);
scheduleRun();
