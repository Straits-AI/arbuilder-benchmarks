#![cfg_attr(not(any(test, feature = "export-abi")), no_main)]
#![cfg_attr(not(any(test, feature = "export-abi")), no_std)]
#[macro_use]
extern crate alloc;

use alloc::{vec, vec::Vec};

use stylus_sdk::{
    alloy_primitives::{Address, U256},
    prelude::*,
    storage::{StorageAddress, StorageU256},
};

sol_storage! {
    #[entrypoint]
    pub struct Vault {
        address owner;
        uint256 balance;
    }
}

#[public]
impl Vault {
    pub fn deposit(&mut self, amount: U256) {
        // BUG: cannot borrow `self` as mutable and immutable simultaneously
        // self.vm() borrows self immutably, while self.owner.setter() borrows mutably
        self.owner.set(self.vm().msg_sender());
        let current = self.balance.get();
        self.balance.set(current + amount);
    }

    pub fn get_owner(&self) -> Address {
        self.owner.get()
    }

    pub fn get_balance(&self) -> U256 {
        self.balance.get()
    }
}
