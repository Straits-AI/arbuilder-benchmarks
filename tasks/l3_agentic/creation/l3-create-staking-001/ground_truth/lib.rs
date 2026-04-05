#![cfg_attr(not(any(test, feature = "export-abi")), no_main)]
#![cfg_attr(not(any(test, feature = "export-abi")), no_std)]
#[macro_use]
extern crate alloc;

use alloc::{vec, vec::Vec};
use stylus_sdk::prelude::*;
use alloy_primitives::{Address, U256};

sol_storage! {
    #[entrypoint]
    pub struct Staking {
        mapping(address => uint256) stakes;
        uint256 total_staked;
    }
}

#[public]
impl Staking {
    pub fn stake(&mut self) {
        let sender = self.vm().msg_sender();
        let amount = self.vm().msg_value();
        let current = self.stakes.get(sender);
        self.stakes.setter(sender).set(current + amount);
        let total = self.total_staked.get();
        self.total_staked.set(total + amount);
    }

    pub fn unstake(&mut self) {
        let sender = self.vm().msg_sender();
        let amount = self.stakes.get(sender);
        if amount == U256::ZERO {
            return;
        }
        self.stakes.setter(sender).set(U256::ZERO);
        let total = self.total_staked.get();
        self.total_staked.set(total - amount);
    }

    pub fn stake_of(&self, account: Address) -> U256 {
        self.stakes.get(account)
    }

    pub fn total_staked(&self) -> U256 {
        self.total_staked.get()
    }
}
