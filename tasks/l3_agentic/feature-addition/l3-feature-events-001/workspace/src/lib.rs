#![cfg_attr(not(any(test, feature = "export-abi")), no_main)]
#![cfg_attr(not(any(test, feature = "export-abi")), no_std)]
#[macro_use]
extern crate alloc;

use alloc::{vec, vec::Vec};
use stylus_sdk::prelude::*;
use alloy_primitives::U256;

sol_storage! {
    #[entrypoint]
    pub struct Ticker {
        uint256 count;
    }
}

#[public]
impl Ticker {
    pub fn get_count(&self) -> U256 {
        self.count.get()
    }

    pub fn increment(&mut self) {
        let c = self.count.get();
        self.count.set(c + U256::from(1));
    }
}
