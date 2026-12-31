//! Pure environment-variable parsing helpers. Callers inject the lookup so
//! tests never mutate the process environment.

/// Environment lookup abstraction: `|name| value`.
pub type EnvLookup<'a> = &'a dyn Fn(&str) -> Option<String>;

const FALSE_LITERALS: [&str; 4] = ["0", "false", "no", "off"];

/// Returns the trimmed value, or `None` when unset or blank.
pub fn trimmed(env: EnvLookup<'_>, name: &str) -> Option<String> {
    env(name).map(|v| v.trim().to_string()).filter(|v| !v.is_empty())
}

/// Returns the trimmed value or `default` when unset or blank.
pub fn string_or(env: EnvLookup<'_>, name: &str, default: &str) -> String {
    trimmed(env, name).unwrap_or_else(|| default.to_string())
}

/// Boolean flag: unset/blank -> `default`; otherwise false only for `0/false/no/off`.
pub fn bool_or(env: EnvLookup<'_>, name: &str, default: bool) -> bool {
    match trimmed(env, name) {
        None => default,
        Some(value) => !FALSE_LITERALS.contains(&value.to_lowercase().as_str()),
    }
}

/// Non-negative finite float; unset, blank, invalid, non-finite or negative -> `default`.
pub fn float_or(env: EnvLookup<'_>, name: &str, default: f64) -> f64 {
    trimmed(env, name)
        .and_then(|v| v.parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(default)
}

/// Builds an injected lookup from `(name, value)` pairs (test helper, shared by all modules).
#[cfg(test)]
pub fn lookup_from(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
    let owned: Vec<(String, String)> =
        pairs.iter().map(|(k, v)| ((*k).to_string(), (*v).to_string())).collect();
    move |name: &str| owned.iter().find(|(key, _)| key == name).map(|(_, value)| value.clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bool_unset_or_blank_uses_default() {
        let env = lookup_from(&[("B", "   ")]);
        assert!(bool_or(&env, "MISSING", true));
        assert!(!bool_or(&env, "MISSING", false));
        assert!(bool_or(&env, "B", true));
        assert!(!bool_or(&env, "B", false));
    }

    #[test]
    fn bool_false_literals_are_case_and_space_insensitive() {
        for raw in ["0", "false", "NO", " Off ", "FALSE"] {
            let pairs = [("X", raw)];
            let env = lookup_from(&pairs);
            assert!(!bool_or(&env, "X", true), "{raw:?} must be false");
        }
    }

    #[test]
    fn bool_other_values_are_true() {
        for raw in ["1", "true", "yes", "on", "anything"] {
            let pairs = [("X", raw)];
            let env = lookup_from(&pairs);
            assert!(bool_or(&env, "X", false), "{raw:?} must be true");
        }
    }

    #[test]
    fn float_rejects_unset_blank_invalid_negative_and_non_finite() {
        let env = lookup_from(&[
            ("BLANK", " "),
            ("BAD", "abc"),
            ("NEG", "-2"),
            ("NAN", "NaN"),
            ("INF", "inf"),
            ("OK", " 0.5 "),
            ("ZERO", "0"),
        ]);
        assert_eq!(float_or(&env, "MISSING", 1.0), 1.0);
        assert_eq!(float_or(&env, "BLANK", 1.0), 1.0);
        assert_eq!(float_or(&env, "BAD", 1.0), 1.0);
        assert_eq!(float_or(&env, "NEG", 1.0), 1.0);
        assert_eq!(float_or(&env, "NAN", 1.0), 1.0);
        assert_eq!(float_or(&env, "INF", 1.0), 1.0);
        assert_eq!(float_or(&env, "OK", 1.0), 0.5);
        assert_eq!(float_or(&env, "ZERO", 1.0), 0.0);
    }
}
