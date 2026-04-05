#![cfg_attr(not(any(test, feature = "export-abi")), no_main)]
#![cfg_attr(not(any(test, feature = "export-abi")), no_std)]
#[macro_use]
extern crate alloc;

use alloc::{vec, vec::Vec};
use stylus_sdk::prelude::*;
use alloy_primitives::{Address, U256};
use alloy_sol_types::sol;

sol! {
    error NotOwner(address caller, address owner);
}

sol_storage! {
    #[entrypoint]
    pub struct MintVault {
        address owner;
        mapping(address => uint256) balances;
        uint256 total_supply;
    }
}

#[public]
impl MintVault {
    pub fn init(&mut self) {
        // Can only be called once — if owner already set, return early
        if self.owner.get() != Address::ZERO {
            return;
        }
        let caller = self.vm().msg_sender();
        self.owner.set(caller);
    }

    pub fn mint(&mut self, to: Address, amount: U256) -> Result<(), Vec<u8>> {
        let caller = self.vm().msg_sender();
        let owner = self.owner.get();
        if caller != owner {
            return Err(NotOwner { caller, owner }.encode());
        }
        let bal = self.balances.get(to);
        self.balances.setter(to).set(bal + amount);
        let supply = self.total_supply.get();
        self.total_supply.set(supply + amount);
        Ok(())
    }

    pub fn balance_of(&self, account: Address) -> U256 {
        self.balances.get(account)
    }

    pub fn total_supply(&self) -> U256 {
        self.total_supply.get()
    }
}
