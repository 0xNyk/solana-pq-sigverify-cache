//! Pure-Rust FIPS 204 ML-DSA-44 (k=4, l=4) verification with explicit
//! precomputed ExpandedPubkey (A_hat, NTT(t1 * 2^d), tr) for validator SigVerify caching.

use sha3::{
    digest::{ExtendableOutput, Update, XofReader},
    Shake128, Shake256,
};

pub const Q: i32 = 8_380_417;
pub const D: u32 = 13;
pub const K: usize = 4;
pub const L: usize = 4;
pub const N: usize = 256;
pub const TAU: usize = 39;
pub const BETA: i32 = 78;
pub const GAMMA1: i32 = 1 << 17;
pub const GAMMA2: i32 = (Q - 1) / 88; // 95_232
pub const OMEGA: usize = 80;
pub const PK_LEN: usize = 1312;
pub const SIG_LEN: usize = 2420;
pub const W1_LEN: usize = 768; // 4 * 192 bytes

/// QINV = Q^{-1} mod 2^32 = 58_728_449 (Q * QINV == 1 mod 2^32).
const QINV: i32 = 58_728_449;

/// Montgomery R^2 * 256^{-1} mod Q, so invNTT cancels both 256 and the R^{-1}
/// factor introduced by Montgomery pointwise multiplication.
const F_MONT_R2: i64 = {
    // 256^{-1} mod Q = 8_347_681
    let inv256: i128 = 8_347_681;
    let r: i128 = (1i128 << 32) % (Q as i128);
    let r2: i128 = (r * r) % (Q as i128);
    ((inv256 * r2) % (Q as i128)) as i64
};

const fn bitrev8(mut x: usize) -> usize {
    let mut r = 0usize;
    let mut i = 0;
    while i < 8 {
        r = (r << 1) | (x & 1);
        x >>= 1;
        i += 1;
    }
    r
}

const fn pow_mod_q(mut base: i128, mut exp: usize) -> i128 {
    let mut acc = 1i128;
    let q = Q as i128;
    while exp > 0 {
        if (exp & 1) == 1 {
            acc = (acc * base) % q;
        }
        base = (base * base) % q;
        exp >>= 1;
    }
    acc
}

/// Precomputed Montgomery-form NTT twiddle factors: zeta^{bitrev8(m)} * 2^32 mod Q.
const ZETA_MONT: [i32; 256] = {
    let mut table = [0i32; 256];
    let r: i128 = (1i128 << 32) % (Q as i128);
    let mut m = 0usize;
    while m < 256 {
        let z = pow_mod_q(1753, bitrev8(m));
        let zm = (z * r) % (Q as i128);
        table[m] = zm as i32;
        m += 1;
    }
    table
};

#[inline(always)]
fn mont_reduce(a: i64) -> i32 {
    let t = (a as i32).wrapping_mul(QINV);
    ((a - (t as i64) * (Q as i64)) >> 32) as i32
}

#[inline(always)]
fn full_reduce(a: i32) -> i32 {
    let mut r = a % Q;
    if r < 0 {
        r += Q;
    }
    r
}

/// Precomputed ML-DSA-44 public key material cached per signer.
///
/// Exact memory footprint:
/// - a_hat:     4 * 4 * 256 * 4 B = 16,384 B
/// - t1_2d_hat: 4 * 256 * 4 B     =  4,096 B
/// - tr:        64 B              =     64 B
/// Total = 20,544 bytes (20.06 KiB).
#[derive(Clone)]
pub struct ExpandedPubkey {
    pub a_hat: [[[i32; N]; L]; K],
    pub t1_2d_hat: [[i32; N]; K],
    pub tr: [u8; 64],
}

impl ExpandedPubkey {
    /// Full public key expansion: pkDecode + ExpandA(rho) + H(pk) + NTT(t1 * 2^d).
    pub fn from_bytes(pk: &[u8; PK_LEN]) -> Self {
        let (rho, t1) = pk_decode(pk);
        let a_hat = expand_a(&rho);
        let tr = compute_tr(pk);
        let t1_2d_hat = compute_t1_2d_hat(&t1);
        Self {
            a_hat,
            t1_2d_hat,
            tr,
        }
    }
}

/// FIPS 204 Algorithm 23: pkDecode for ML-DSA-44.
pub fn pk_decode(pk: &[u8; PK_LEN]) -> ([u8; 32], [[i32; N]; K]) {
    let mut rho = [0u8; 32];
    rho.copy_from_slice(&pk[0..32]);

    let mut t1 = [[0i32; N]; K];
    for i in 0..K {
        let base = 32 + i * 320;
        let poly = &mut t1[i];
        for g in 0..64 {
            let b = &pk[base + g * 5..base + g * 5 + 5];
            let idx = g * 4;
            poly[idx] = (b[0] as i32) | (((b[1] & 0x03) as i32) << 8);
            poly[idx + 1] = ((b[1] >> 2) as i32) | (((b[2] & 0x0f) as i32) << 6);
            poly[idx + 2] = ((b[2] >> 4) as i32) | (((b[3] & 0x3f) as i32) << 4);
            poly[idx + 3] = ((b[3] >> 6) as i32) | ((b[4] as i32) << 2);
        }
    }
    (rho, t1)
}

/// FIPS 204 Algorithm 32: ExpandA(rho) via 16 independent SHAKE-128 XOFs (RejNTTPoly).
pub fn expand_a(rho: &[u8; 32]) -> [[[i32; N]; L]; K] {
    let mut a_hat = [[[0i32; N]; L]; K];
    for r in 0..K {
        for s in 0..L {
            let mut hasher = Shake128::default();
            hasher.update(rho);
            hasher.update(&[s as u8, r as u8]);
            let mut reader = hasher.finalize_xof();

            // Squeeze in 168-byte SHAKE-128 rate blocks (56 triplets per block).
            let mut buf = [0u8; 168];
            let mut j = 0usize;
            while j < N {
                reader.read(&mut buf);
                let mut pos = 0usize;
                while pos < 168 && j < N {
                    let b0 = buf[pos] as i32;
                    let b1 = buf[pos + 1] as i32;
                    let b2 = (buf[pos + 2] & 0x7f) as i32;
                    pos += 3;
                    let z = b0 | (b1 << 8) | (b2 << 16);
                    if z < Q {
                        a_hat[r][s][j] = z;
                        j += 1;
                    }
                }
            }
        }
    }
    a_hat
}

/// FIPS 204 step 6: tr <- H(pk, 64) via SHAKE-256.
pub fn compute_tr(pk: &[u8; PK_LEN]) -> [u8; 64] {
    let mut hasher = Shake256::default();
    hasher.update(pk);
    let mut tr = [0u8; 64];
    hasher.finalize_xof().read(&mut tr);
    tr
}

/// Precompute NTT(t1 * 2^d) for all K=4 polynomials.
pub fn compute_t1_2d_hat(t1: &[[i32; N]; K]) -> [[i32; N]; K] {
    let mut out = [[0i32; N]; K];
    for k in 0..K {
        for n in 0..N {
            out[k][n] = t1[k][n] << D;
        }
        ntt_in_place(&mut out[k]);
    }
    out
}

/// FIPS 204 Algorithm 41: forward NTT in place.
#[inline]
pub fn ntt_in_place(a: &mut [i32; N]) {
    let mut m = 0usize;
    let mut len = 128usize;
    while len >= 1 {
        let mut start = 0usize;
        while start < N {
            m += 1;
            let zeta = ZETA_MONT[m] as i64;
            for j in start..(start + len) {
                let t = mont_reduce(zeta * (a[j + len] as i64));
                a[j + len] = a[j] - t;
                a[j] += t;
            }
            start += 2 * len;
        }
        len >>= 1;
    }
}

/// FIPS 204 Algorithm 42: inverse NTT in place, scaled by R^2 * 256^{-1} mod Q
/// to cancel both 256 and the R^{-1} from Montgomery pointwise products.
#[inline]
pub fn inv_ntt_in_place(a: &mut [i32; N]) {
    let mut m = 256usize;
    let mut len = 1usize;
    while len < N {
        let mut start = 0usize;
        while start < N {
            m -= 1;
            let zeta = -(ZETA_MONT[m] as i64);
            for j in start..(start + len) {
                let t = a[j];
                a[j] = t + a[j + len];
                a[j + len] = mont_reduce(zeta * ((t - a[j + len]) as i64));
            }
            start += 2 * len;
        }
        len <<= 1;
    }
    for coeff in a.iter_mut() {
        *coeff = full_reduce(mont_reduce(F_MONT_R2 * (*coeff as i64)));
    }
}

/// FIPS 204 Algorithm 27 + 21: sigDecode for ML-DSA-44.
pub fn sig_decode(sig: &[u8; SIG_LEN]) -> Option<([u8; 32], [[i32; N]; L], [[u8; N]; K])> {
    let mut c_tilde = [0u8; 32];
    c_tilde.copy_from_slice(&sig[0..32]);

    // Decode z: 4 polynomials x 576 bytes (18 bits/coeff, 4 coeffs per 9 bytes).
    let mut z = [[0i32; N]; L];
    for i in 0..L {
        let base = 32 + i * 576;
        let poly = &mut z[i];
        for g in 0..64 {
            let b = &sig[base + g * 9..base + g * 9 + 9];
            let idx = g * 4;
            let u0 = (b[0] as i32) | ((b[1] as i32) << 8) | (((b[2] & 0x03) as i32) << 16);
            let u1 =
                ((b[2] >> 2) as i32) | ((b[3] as i32) << 6) | (((b[4] & 0x0f) as i32) << 14);
            let u2 =
                ((b[4] >> 4) as i32) | ((b[5] as i32) << 4) | (((b[6] & 0x3f) as i32) << 12);
            let u3 = ((b[6] >> 6) as i32) | ((b[7] as i32) << 2) | ((b[8] as i32) << 10);
            poly[idx] = GAMMA1 - u0;
            poly[idx + 1] = GAMMA1 - u1;
            poly[idx + 2] = GAMMA1 - u2;
            poly[idx + 3] = GAMMA1 - u3;
        }
    }

    // HintBitUnpack: 84 bytes at sig[2336..2420].
    let y = &sig[32 + L * 576..SIG_LEN];
    let mut h = [[0u8; N]; K];
    let mut index = 0usize;
    for i in 0..K {
        let limit = y[OMEGA + i] as usize;
        if limit < index || limit > OMEGA {
            return None;
        }
        let first = index;
        while index < limit {
            if index > first && y[index - 1] >= y[index] {
                return None;
            }
            h[i][y[index] as usize] = 1;
            index += 1;
        }
    }
    for &byte in &y[index..OMEGA] {
        if byte != 0 {
            return None;
        }
    }

    Some((c_tilde, z, h))
}

/// FIPS 204 Algorithm 29: SampleInBall(c_tilde, tau=39).
fn sample_in_ball(c_tilde: &[u8; 32]) -> [i32; N] {
    let mut hasher = Shake256::default();
    hasher.update(c_tilde);
    let mut reader = hasher.finalize_xof();

    let mut sign_bytes = [0u8; 8];
    reader.read(&mut sign_bytes);
    let mut signs = u64::from_le_bytes(sign_bytes);

    let mut c = [0i32; N];
    let mut b = [0u8; 1];
    for i in (N - TAU)..N {
        let j = loop {
            reader.read(&mut b);
            if (b[0] as usize) <= i {
                break b[0] as usize;
            }
        };
        c[i] = c[j];
        c[j] = 1 - 2 * ((signs & 1) as i32);
        signs >>= 1;
    }
    c
}

/// FIPS 204 Algorithm 36 & 40: Decompose and UseHint for gamma2 = (Q-1)/88 = 95232.
#[inline(always)]
fn use_hint(h: u8, r: i32) -> i32 {
    let r_plus = full_reduce(r);
    let two_g2 = 2 * GAMMA2;
    let mut r0 = r_plus % two_g2;
    if r0 > GAMMA2 {
        r0 -= two_g2;
    }
    let (r1, r0) = if r_plus - r0 == Q - 1 {
        (0, r0 - 1)
    } else {
        ((r_plus - r0) / two_g2, r0)
    };
    if h == 0 {
        r1
    } else if r0 > 0 {
        if r1 == 43 { 0 } else { r1 + 1 }
    } else if r1 == 0 {
        43
    } else {
        r1 - 1
    }
}

/// FIPS 204 Algorithm 28: w1Encode for gamma2 = (Q-1)/88 (6 bits per coeff).
#[inline]
fn w1_encode(w1: &[[i32; N]; K], out: &mut [u8; W1_LEN]) {
    for i in 0..K {
        let base = i * 192;
        let poly = &w1[i];
        for g in 0..64 {
            let idx = g * 4;
            let c0 = poly[idx] as u32;
            let c1 = poly[idx + 1] as u32;
            let c2 = poly[idx + 2] as u32;
            let c3 = poly[idx + 3] as u32;
            let ob = base + g * 3;
            out[ob] = (c0 | (c1 << 6)) as u8;
            out[ob + 1] = ((c1 >> 2) | (c2 << 4)) as u8;
            out[ob + 2] = ((c2 >> 4) | (c3 << 2)) as u8;
        }
    }
}

/// Verify an ML-DSA-44 signature using a precomputed ExpandedPubkey (cached path).
/// Executes full FIPS 204 Algorithm 3 / 8 verification math.
pub fn verify_expanded(epk: &ExpandedPubkey, msg: &[u8], ctx: &[u8], sig: &[u8; SIG_LEN]) -> bool {
    if ctx.len() > 255 {
        return false;
    }

    let Some((c_tilde, mut z, h)) = sig_decode(sig) else {
        return false;
    };

    // Norm check ||z||_inf < gamma1 - beta.
    let bound = GAMMA1 - BETA;
    for poly in &z {
        for &coeff in poly {
            if coeff.abs() >= bound {
                return false;
            }
        }
    }

    // mu <- SHAKE256(tr || 0x00 || len(ctx) || ctx || msg, 64)
    let mut h_mu = Shake256::default();
    h_mu.update(&epk.tr);
    h_mu.update(&[0u8, ctx.len() as u8]);
    h_mu.update(ctx);
    h_mu.update(msg);
    let mut mu = [0u8; 64];
    h_mu.finalize_xof().read(&mut mu);

    // c <- SampleInBall(c_tilde)
    let mut c_hat = sample_in_ball(&c_tilde);
    ntt_in_place(&mut c_hat);

    // z_hat <- NTT(z)
    for l in 0..L {
        ntt_in_place(&mut z[l]);
    }

    // w'_approx <- invNTT(A_hat * z_hat - c_hat * t1_2d_hat)
    let mut w1 = [[0i32; N]; K];
    for k in 0..K {
        let mut w_poly = [0i32; N];
        for n in 0..N {
            let mut acc: i64 = 0;
            for l in 0..L {
                acc += (epk.a_hat[k][l][n] as i64) * (z[l][n] as i64);
            }
            let az = mont_reduce(acc);
            let ct = mont_reduce((c_hat[n] as i64) * (epk.t1_2d_hat[k][n] as i64));
            w_poly[n] = az - ct;
        }
        inv_ntt_in_place(&mut w_poly);
        for n in 0..N {
            w1[k][n] = use_hint(h[k][n], w_poly[n]);
        }
    }

    // c_tilde' <- SHAKE256(mu || w1Encode(w'_1), 32)
    let mut w1_bytes = [0u8; W1_LEN];
    w1_encode(&w1, &mut w1_bytes);
    let mut h_c = Shake256::default();
    h_c.update(&mu);
    h_c.update(&w1_bytes);
    let mut c_tilde_p = [0u8; 32];
    h_c.finalize_xof().read(&mut c_tilde_p);

    c_tilde == c_tilde_p
}

/// Baseline uncached ML-DSA-44 verification: expands pk on every call.
pub fn verify_uncached(pk: &[u8; PK_LEN], msg: &[u8], ctx: &[u8], sig: &[u8; SIG_LEN]) -> bool {
    let epk = ExpandedPubkey::from_bytes(pk);
    verify_expanded(&epk, msg, ctx, sig)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fips204::ml_dsa_44;
    use fips204::traits::{KeyGen, SerDes, Signer, Verifier};

    #[test]
    fn expanded_pubkey_exact_size() {
        assert_eq!(std::mem::size_of::<ExpandedPubkey>(), 20_544);
    }

    #[test]
    fn bit_for_bit_equivalence_valid_and_tampered() {
        for seed_idx in 0u8..40 {
            let mut seed = [0u8; 32];
            seed[0] = seed_idx;
            seed[1] = seed_idx.wrapping_mul(37).wrapping_add(11);
            let (pk, sk) = ml_dsa_44::KG::keygen_from_seed(&seed);
            let pk_bytes = pk.into_bytes();
            let msg = format!("solana-mainnet-tx-payload-{seed_idx}");
            let ctx: &[u8] = if seed_idx % 2 == 0 {
                b""
            } else {
                b"solana-txv2"
            };
            let sig = sk.try_sign(msg.as_bytes(), ctx).expect("sign");

            let ref_pk = ml_dsa_44::PublicKey::try_from_bytes(pk_bytes).expect("pk");
            let epk = ExpandedPubkey::from_bytes(&pk_bytes);

            // 1. Valid signature: all 3 verifiers accept.
            assert!(ref_pk.verify(msg.as_bytes(), &sig, ctx));
            assert!(verify_uncached(&pk_bytes, msg.as_bytes(), ctx, &sig));
            assert!(verify_expanded(&epk, msg.as_bytes(), ctx, &sig));

            // 2. Tampered message: all 3 reject.
            let mut bad_msg = msg.as_bytes().to_vec();
            bad_msg[0] ^= 0x01;
            assert!(!ref_pk.verify(&bad_msg, &sig, ctx));
            assert!(!verify_uncached(&pk_bytes, &bad_msg, ctx, &sig));
            assert!(!verify_expanded(&epk, &bad_msg, ctx, &sig));

            // 3. Tampered signature in c_tilde, z, and hint regions: all 3 reject.
            for &flip_pos in &[0usize, 15, 100, 1200, 2350, 2419] {
                let mut bad_sig = sig;
                bad_sig[flip_pos] ^= 0x80;
                let r_ref = ref_pk.verify(msg.as_bytes(), &bad_sig, ctx);
                let r_unc = verify_uncached(&pk_bytes, msg.as_bytes(), ctx, &bad_sig);
                let r_exp = verify_expanded(&epk, msg.as_bytes(), ctx, &bad_sig);
                assert_eq!(r_ref, r_unc, "mismatch uncached at flip_pos={flip_pos}");
                assert_eq!(r_ref, r_exp, "mismatch expanded at flip_pos={flip_pos}");
                assert!(!r_exp, "tampered sig accepted at flip_pos={flip_pos}");
            }

            // 4. Tampered public key: all 3 reject.
            let mut bad_pk = pk_bytes;
            bad_pk[0] ^= 0x04;
            let bad_ref = ml_dsa_44::PublicKey::try_from_bytes(bad_pk).expect("bad pk");
            let bad_epk = ExpandedPubkey::from_bytes(&bad_pk);
            assert!(!bad_ref.verify(msg.as_bytes(), &sig, ctx));
            assert!(!verify_uncached(&bad_pk, msg.as_bytes(), ctx, &sig));
            assert!(!verify_expanded(&bad_epk, msg.as_bytes(), ctx, &sig));
        }
    }

    #[test]
    fn rejects_oversized_context() {
        let seed = [7u8; 32];
        let (pk, sk) = ml_dsa_44::KG::keygen_from_seed(&seed);
        let pk_bytes = pk.into_bytes();
        let sig = sk.try_sign(b"hello", b"").expect("sign");
        let epk = ExpandedPubkey::from_bytes(&pk_bytes);
        let big_ctx = [0u8; 256];
        assert!(!verify_expanded(&epk, b"hello", &big_ctx, &sig));
    }
}
