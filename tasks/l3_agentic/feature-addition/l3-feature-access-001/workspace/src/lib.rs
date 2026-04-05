#![cfg_attr(not(any(test, feature = "export-abi")), no_main)]
#![cfg_attr(not(any(test, feature = "export-abi")), no_std)]
#[macro_use]
extern crate alloc;

use alloc::{vec, vec::Vec};
use stylus_sdk::prelude::*;
use alloy_primitives::{Address, U256};

sol_storage! {
    #[entrypoint]
    pub struct MintVault {
        mapping(address => uint256) balances;
        uint256 total_supply;
    }
}

#[public]
impl MintVault {
    pub fn mint(&mut self, to: Address, amount: U256) {
        let bal = self.balances.get(to);
        self.balances.setter(to).set(bal + amount);
        let supply = self.total_supply.get();
        self.total_supply.set(supply + amount);
    }

    pub fn balance_of(&self, account: Address) -> U256 {
        self.balances.get(account)
    }

    pub fn total_supply(&self) -> U256 {
        self.total_supply.get()
    }
}
