#![cfg_attr(not(any(test, feature = "export-abi")), no_main)]
#![cfg_attr(not(any(test, feature = "export-abi")), no_std)]
#[macro_use]
extern crate alloc;

use alloc::{string::String, vec, vec::Vec};
use stylus_sdk::prelude::*;
use alloy_primitives::{Address, U256};

sol_storage! {
    #[entrypoint]
    pub struct ERC20 {
        mapping(address => uint256) balances;
        uint256 total_supply;
    }
}

#[public]
impl ERC20 {
    pub fn name(&self) -> String {
        "BenchToken".into()
    }

    pub fn symbol(&self) -> String {
        "BNCH".into()
    }

    pub fn total_supply(&self) -> U256 {
        self.total_supply.get()
    }

    pub fn balance_of(&self, account: Address) -> U256 {
        self.balances.get(account)
    }

    pub fn transfer(&mut self, to: Address, amount: U256) -> bool {
        let sender = self.vm().msg_sender();
        let sender_bal = self.balances.get(sender);
        if sender_bal < amount {
            return false;
        }
        self.balances.setter(sender).set(sender_bal - amount);
        let to_bal = self.balances.get(to);
        self.balances.setter(to).set(to_bal + amount);
        true
    }
}
