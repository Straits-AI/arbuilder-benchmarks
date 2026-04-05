#![cfg_attr(not(any(test, feature = "export-abi")), no_main)]
#![cfg_attr(not(any(test, feature = "export-abi")), no_std)]
#[macro_use]
extern crate alloc;

use alloc::{vec, vec::Vec};
use stylus_sdk::prelude::*;
use alloy_primitives::U256;
use alloy_sol_types::sol;

sol! {
    event CountChanged(uint256 oldValue, uint256 newValue);
}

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
        let new_val = c + U256::from(1);
        self.count.set(new_val);
        self.vm().log(CountChanged {
            oldValue: c,
            newValue: new_val,
        });
    }
}
