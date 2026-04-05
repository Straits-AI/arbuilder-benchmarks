#![cfg_attr(not(any(test, feature = "export-abi")), no_main)]
#![cfg_attr(not(any(test, feature = "export-abi")), no_std)]
#[macro_use]
extern crate alloc;

use alloc::{vec, vec::Vec};

use alloc::string::String;
use stylus_sdk::{
    alloy_primitives::{Address, U256},
    prelude::*,
    storage::{StorageAddress, StorageMap, StorageU256},
};

sol_storage! {
    #[entrypoint]
    pub struct Erc20 {
        uint256 total_supply;
        mapping(address => uint256) balances;
    }
}

#[public]
impl Erc20 {
    pub fn name(&self) -> String {
        String::from("BenchToken")
    }

    pub fn symbol(&self) -> String {
        String::from("BENCH")
    }

    pub fn total_supply(&self) -> U256 {
        self.total_supply.get()
    }

    pub fn balance_of(&self, account: Address) -> U256 {
        self.balances.get(account)
    }

    pub fn transfer(&mut self, to: Address, amount: U256) -> bool {
        let sender = self.vm().msg_sender();
        let sender_balance = self.balances.get(sender);
        if sender_balance < amount {
            return false;
        }
        self.balances.insert(sender, sender_balance - amount);
        let recipient_balance = self.balances.get(to);
        self.balances.insert(to, recipient_balance + amount);
        true
    }
}
