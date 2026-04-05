#![cfg_attr(not(any(test, feature = "export-abi")), no_main)]
#![cfg_attr(not(any(test, feature = "export-abi")), no_std)]
#[macro_use]
extern crate alloc;

use alloc::{vec, vec::Vec};
use stylus_sdk::prelude::*;
use alloy_primitives::{Address, U256};

sol_storage! {
    #[entrypoint]
    pub struct Ledger {
        mapping(address => uint256) balances;
    }
}

#[public]
impl Ledger {
    pub fn record(&mut self) {
        // BUG: borrow checker error — self.vm() borrows self while .setter() also borrows self
        self.balances.setter(self.vm().msg_sender()).set(self.vm().msg_value());
    }

    pub fn check(&self, who: Address) -> U256 {
        self.balances.get(who)
    }
}
