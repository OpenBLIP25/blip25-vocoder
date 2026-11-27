//! Where the test material lives.
//!
//! Two bodies of material are used:
//!
//! * The repository corpus, `tests/golden_corpus.bin`: Open Speech Repository
//!   speech plus synthetic sources. It is compiled in; see [`golden_corpus`].
//! * The reference vocoder's test vectors. They are not redistributable, so
//!   every tool that needs them resolves their location the same way, through
//!   [`vectors_root`]: the `--vectors <dir>` option, then the `BLIP25_VECTORS`
//!   environment variable, then `reference-material/Vectors` at the repository
//!   root.

use std::path::{Path, PathBuf};
use std::str::FromStr;

pub use crate::testkit::{load as golden_corpus, Cursor, Source, RATES};

/// Environment variable naming the reference-vector root.
pub const VECTORS_ENV: &str = "BLIP25_VECTORS";

/// The repository root, two levels above this crate.
pub fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .expect("the crate sits two levels below the repository root")
        .to_path_buf()
}

/// Command-line arguments, consumed option by option.
pub struct Args(Vec<String>);

impl Args {
    /// The process arguments, without the program name.
    pub fn from_env() -> Self {
        Args(std::env::args().skip(1).collect())
    }

    /// Remove `name` if present and report whether it was.
    pub fn flag(&mut self, name: &str) -> bool {
        let at = self.0.iter().position(|a| a == name);
        at.map(|i| self.0.remove(i)).is_some()
    }

    /// Remove `name <value>` if present and return the value.
    pub fn value(&mut self, name: &str) -> Option<String> {
        let at = self.0.iter().position(|a| a == name)?;
        if at + 1 >= self.0.len() {
            fail(&format!("{name} needs a value"));
        }
        self.0.remove(at);
        Some(self.0.remove(at))
    }

    /// Like [`Args::value`], parsed. Exits with a message on a bad value.
    pub fn parsed<T: FromStr>(&mut self, name: &str) -> Option<T> {
        let v = self.value(name)?;
        Some(
            v.parse()
                .unwrap_or_else(|_| fail(&format!("{name}: cannot parse {v:?}"))),
        )
    }

    /// Remove and return the first remaining argument.
    pub fn positional(&mut self) -> Option<String> {
        (!self.0.is_empty()).then(|| self.0.remove(0))
    }

    /// Exit with a message if any argument was not consumed.
    pub fn finish(self) {
        if !self.0.is_empty() {
            fail(&format!("unexpected argument(s): {}", self.0.join(" ")));
        }
    }
}

fn fail(message: &str) -> ! {
    eprintln!("error: {message}");
    std::process::exit(2)
}

/// The reference-vector root: `--vectors <dir>`, else `BLIP25_VECTORS`, else
/// `reference-material/Vectors` in the repository. Not checked for existence.
pub fn vectors_root(args: &mut Args) -> PathBuf {
    args.value("--vectors")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os(VECTORS_ENV).map(PathBuf::from))
        .unwrap_or_else(|| repo_root().join("reference-material/Vectors"))
}

/// The rate-conversion vector set, `<root>/tv-rc`, checked to contain `marker`
/// (a file or directory the calling tool cannot work without).
///
/// A root that is itself the `tv-rc` directory is accepted too. If the marker
/// is in neither place the process exits with a message saying where it looked
/// and how to point it elsewhere.
pub fn rate_conversion_vectors(args: &mut Args, marker: &str) -> PathBuf {
    let root = vectors_root(args);
    for dir in [root.join("tv-rc"), root.clone()] {
        if dir.join(marker).exists() {
            return dir;
        }
    }
    corpus_not_found(&root.join("tv-rc").join(marker))
}

/// Exit, reporting that `wanted` is missing and how to supply the vectors.
pub fn corpus_not_found(wanted: &Path) -> ! {
    eprintln!(
        "reference corpus not found: {} does not exist.\n\
         The reference vectors are not redistributable and are not in this repository.\n\
         Pass --vectors <dir> or set {VECTORS_ENV} to the directory that contains tv-rc/.",
        wanted.display()
    );
    std::process::exit(2)
}
