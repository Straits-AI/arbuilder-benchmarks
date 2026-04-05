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
    pub struct Counter {
        address owner;
        uint256 count;
    }
}

#[public]
impl Counter {
    pub fn init(&mut self) {
        let sender = self.vm().msg_sender();
        self.owner.set(sender);
    }

    pub fn get_count(&self) -> U256 {
        self.count.get()
    }

    pub fn get_owner(&self) -> Address {
        self.owner.get()
    }

    pub fn increment(&mut self) {
        let sender = self.vm().msg_sender();
        let owner = self.owner.get();
        assert_eq!(sender, owner, "Only owner can increment");
        let current = self.count.get();
        self.count.set(current + U256::from(1));
    }

    pub fn decrement(&mut self) {
        let current = self.count.get();
        if current > U256::ZERO {
            self.count.set(current - U256::from(1));
        }
    }
}
