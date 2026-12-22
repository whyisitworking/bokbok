//! Input handling shared by the front end's test probes.
use std::io::{self, Read};

/// Reads NUL-separated items from stdin. A NUL after the last item is optional.
pub fn read_nul_separated() -> io::Result<Vec<Vec<u8>>> {
    let mut input = Vec::new();
    io::stdin().read_to_end(&mut input)?;
    let mut items: Vec<Vec<u8>> = input.split(|&byte| byte == 0).map(<[u8]>::to_vec).collect();
    items.pop_if(|last| last.is_empty());
    Ok(items)
}
